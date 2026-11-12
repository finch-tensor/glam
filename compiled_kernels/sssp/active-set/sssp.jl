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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12364_nnz_count#12373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#12363, #active#12364, D, D_new, G, ##active#12364_nnz_count#12373
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_63ea632e7ec847eda815e0af2da995e9_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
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

function kernel_63ea632e7ec847eda815e0af2da995e9(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_63ea632e7ec847eda815e0af2da995e9_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#12365, #D_prev#12363, #active#12364, #changed#12366, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_86e6fe7ad7ee45f3a4a08445d1b667d5_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_86e6fe7ad7ee45f3a4a08445d1b667d5(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_86e6fe7ad7ee45f3a4a08445d1b667d5_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12364_alt#12370, ##active#12364_in_dense#12372, #D_new_new#12365, #D_prev#12363, #active#12364, #changed#12366, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d2c76ddcf8324ac081bf2b3228be99f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_d2c76ddcf8324ac081bf2b3228be99f0(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_d2c76ddcf8324ac081bf2b3228be99f0_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12366 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_in_dense#12372, #D_new_new#12365, #D_prev#12363, #active#12364, #changed#12366, D, G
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
    Finch.@finch_kernel function kernel_8aad0db6d6e14f369daffca1790a3da7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_8aad0db6d6e14f369daffca1790a3da7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_8aad0db6d6e14f369daffca1790a3da7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#12364_stored#12389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12390 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_size#12388 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_est#12392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_use_dense#12387 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12387, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_ee257467625545c09aaf805da9997e0a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_ee257467625545c09aaf805da9997e0a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ee257467625545c09aaf805da9997e0a_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_nnz_count#12386 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12365_alt#12383, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G, ##D_new_new#12365_nnz_count#12386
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
    Finch.@finch_kernel function kernel_a9ee00f0ed764244a05dcfbe676c05a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_a9ee00f0ed764244a05dcfbe676c05a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_a9ee00f0ed764244a05dcfbe676c05a5_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#12365_stored#12393 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_size#12394 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_use_dense#12387 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_to_sparse#12395 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_to_sparse#12395, ##D_new_new#12365_use_dense#12387, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_c3d0a88b9289441d9dfba6ca37578464_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_c3d0a88b9289441d9dfba6ca37578464(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_c3d0a88b9289441d9dfba6ca37578464_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_use_dense#12387 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12387, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_741335dcd2a7490cad7a03a1ece4b773_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_741335dcd2a7490cad7a03a1ece4b773(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_741335dcd2a7490cad7a03a1ece4b773_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_use_dense#12387 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12387, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_8c3cb7b33fcc42b8b4564db8fe9d8500_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_8c3cb7b33fcc42b8b4564db8fe9d8500(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8c3cb7b33fcc42b8b4564db8fe9d8500_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#12365_use_dense#12387 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_7af954d5919a4c05aaf4756e340af4b2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_7af954d5919a4c05aaf4756e340af4b2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_7af954d5919a4c05aaf4756e340af4b2_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#12364_alt#12370_stored#12398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12399 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_size#12397 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_est#12401 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_use_dense#12396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12396, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_7e03afcfa30647ffb8c95373d40f0aef_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_7e03afcfa30647ffb8c95373d40f0aef(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_7e03afcfa30647ffb8c95373d40f0aef_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_nnz_count#12386 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12365_alt#12383, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G, ##D_new_new#12365_nnz_count#12386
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
    Finch.@finch_kernel function kernel_443380320959440badb672644a13979e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_443380320959440badb672644a13979e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_443380320959440badb672644a13979e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#12365_stored#12402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_size#12403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_use_dense#12396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_to_sparse#12404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_to_sparse#12404, ##D_new_new#12365_use_dense#12396, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_c3d0a88b9289441d9dfba6ca37578464

# block kernel 13
# arguments: #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_use_dense#12396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12396, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_741335dcd2a7490cad7a03a1ece4b773

# block kernel 14
# arguments: ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_use_dense#12396 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_use_dense#12396, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_b85990804f234b5cb79f49a9bfcba137_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_b85990804f234b5cb79f49a9bfcba137(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_b85990804f234b5cb79f49a9bfcba137_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#12365_use_dense#12396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_7af954d5919a4c05aaf4756e340af4b2

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_68b1f5ab62e449988c64f758cc970ea1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_68b1f5ab62e449988c64f758cc970ea1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_68b1f5ab62e449988c64f758cc970ea1_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_stored#12377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_size#12375 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_est#12378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_585ecb5d19b14841be3eb32ecf21852c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_585ecb5d19b14841be3eb32ecf21852c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_585ecb5d19b14841be3eb32ecf21852c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12364_nnz_count#12373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G, ##active#12364_nnz_count#12373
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
    Finch.@finch_kernel function kernel_02c8b64b016f4e9aafc7f3effef3ff74_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_02c8b64b016f4e9aafc7f3effef3ff74(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_02c8b64b016f4e9aafc7f3effef3ff74_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#12364_stored#12379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_size#12380 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_to_sparse#12381 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_to_sparse#12381, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_ac37dce2c77048c8ad1a526c96454452_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_ac37dce2c77048c8ad1a526c96454452(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ac37dce2c77048c8ad1a526c96454452_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_c05d8ab14dd248c3b8fb9e7c976d00bf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_351d9843e1594943a0e567633ce49560_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_351d9843e1594943a0e567633ce49560(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_351d9843e1594943a0e567633ce49560_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_e0a45929105d42c3a1175fea6c9454e1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e0a45929105d42c3a1175fea6c9454e1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e0a45929105d42c3a1175fea6c9454e1_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#12376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12365_stored#12377 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_size#12375 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_est#12378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_585ecb5d19b14841be3eb32ecf21852c

# block kernel 24
# arguments: ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12364_nnz_count#12373 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G, ##active#12364_nnz_count#12373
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
    Finch.@finch_kernel function kernel_5cf13c1438854662aa09f68386a4d9d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_5cf13c1438854662aa09f68386a4d9d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5cf13c1438854662aa09f68386a4d9d0_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#12364_stored#12379 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12364_size#12380 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_to_sparse#12381 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_to_sparse#12381, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_ac37dce2c77048c8ad1a526c96454452

# block kernel 26
# arguments: #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
# reuses kernel_c05d8ab14dd248c3b8fb9e7c976d00bf

# block kernel 27
# arguments: ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_186e0d1967c74b44b218af0aace625ff_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_186e0d1967c74b44b218af0aace625ff(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_186e0d1967c74b44b218af0aace625ff_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#12364_use_dense#12374 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_in_dense#12372, ##active#12364_use_dense#12374, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, D, G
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
    Finch.@finch_kernel function kernel_a77856f88e874705a3d409a219406c49_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_a77856f88e874705a3d409a219406c49(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a77856f88e874705a3d409a219406c49_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_in_dense#12372, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, #changed#12366, D, G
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
    Finch.@finch_kernel function kernel_9d9b64fde6cb4bd5a15596883bfc5705_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_9d9b64fde6cb4bd5a15596883bfc5705(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_9d9b64fde6cb4bd5a15596883bfc5705_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#12364_alt#12370 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12363 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_alt#12383 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12365 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12364 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_alt#12383, ##D_new_new#12365_in_dense#12385, ##active#12364_alt#12370, ##active#12364_in_dense#12372, #D_new_new#12365, #D_prev#12363, #G_stored#12391, #G_stored#12400, #active#12364, #changed#12366, D, G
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
    Finch.@finch_kernel function kernel_ee55fdc514ba4668998d6fdc282c6b11_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_ee55fdc514ba4668998d6fdc282c6b11(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_ee55fdc514ba4668998d6fdc282c6b11_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#12364_in_dense#12372 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12364_in_alt#12382 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_in_dense#12385, ##active#12364_in_alt#12382, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_927b635ace0041b7aaa326461cd06942_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_927b635ace0041b7aaa326461cd06942(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_927b635ace0041b7aaa326461cd06942_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#12365_in_dense#12385 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12365_in_alt#12405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12365_in_alt#12405, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b8c54f2987a44f59bb8f85f029d197e2_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_b8c54f2987a44f59bb8f85f029d197e2(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_b8c54f2987a44f59bb8f85f029d197e2_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nG0, D, D_new, _active_12364, _D_prev_12363, __active_12364_nnz_count_12373, _init_arg_12369, _D_new_new_12365, __D_new_new_12365_nnz_count_12386, _changed_12366, _init_arg_12371, __active_12364_alt_12370, __active_12364_in_dense_12372, _init_arg_12384, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, _G_stored_12391, _G_stored_12400, __D_new_new_12365_size_12388, __active_12364_stored_12389, _G_size_12390, __D_new_new_12365_est_12392, __D_new_new_12365_use_dense_12387, __D_new_new_12365_stored_12393, __D_new_new_12365_size_12394, __D_new_new_12365_to_sparse_12395, __D_new_new_12365_size_12397, ___active_12364_alt_12370_stored_12398, _G_size_12399, __D_new_new_12365_est_12401, __D_new_new_12365_use_dense_12396, __D_new_new_12365_stored_12402, __D_new_new_12365_size_12403, __D_new_new_12365_to_sparse_12404, __active_12364_size_12375, _D_stored_12376, __D_new_new_12365_stored_12377, __active_12364_est_12378, __active_12364_use_dense_12374, __active_12364_stored_12379, __active_12364_size_12380, __active_12364_to_sparse_12381, __active_12364_in_alt_12382, __D_new_new_12365_in_alt_12405
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _active_12364 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    _D_prev_12363 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    __active_12364_nnz_count_12373 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_12363, _active_12364, D, D_new, G, __active_12364_nnz_count_12373, ) = kernel_63ea632e7ec847eda815e0af2da995e9(D, source, D_new, G, _active_12364, _D_prev_12363, __active_12364_nnz_count_12373, finch_size(D, 0))
    _init_arg_12369 = glam_size(D_new, 0)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_12365 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12369[]))), Int(_init_arg_12369[])))
    _init_arg_12369 = glam_release!(_init_arg_12369, glam_args)
    __D_new_new_12365_nnz_count_12386 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_12366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_12365, _D_prev_12363, _active_12364, _changed_12366, D, G, ) = kernel_86e6fe7ad7ee45f3a4a08445d1b667d5(_D_new_new_12365, _D_prev_12363, _active_12364, D, G, _changed_12366)
    _init_arg_12371 = glam_size(_active_12364, 0)
    __active_12364_alt_12370 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12371[]))), Int(_init_arg_12371[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12371[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12371 = glam_release!(_init_arg_12371, glam_args)
    __active_12364_in_dense_12372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _D_prev_12363, _active_12364, _changed_12366, D, G, ) = kernel_d2c76ddcf8324ac081bf2b3228be99f0(__active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _active_12364, _changed_12366, D, G, __active_12364_in_dense_12372)
    _init_arg_12384 = glam_size(_D_new_new_12365, 0)
    __D_new_new_12365_alt_12383 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12384[]))), Int(_init_arg_12384[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12384[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12384 = glam_release!(_init_arg_12384, glam_args)
    __D_new_new_12365_in_dense_12385 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _D_prev_12363, _active_12364, _changed_12366, D, G, ) = kernel_8aad0db6d6e14f369daffca1790a3da7(__D_new_new_12365_alt_12383, __active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _D_prev_12363, _active_12364, _changed_12366, D, G, __D_new_new_12365_in_dense_12385)
    _G_stored_12391 = glam_dimension_size(G, 1)
    _G_stored_12400 = glam_dimension_size(G, 1)
    while _changed_12366[]
        _changed_12366 = glam_release!(_changed_12366, glam_args)
        __D_new_new_12365_in_dense_12385 = glam_release!(__D_new_new_12365_in_dense_12385, glam_args)
        if __active_12364_in_dense_12372[]
            __active_12364_in_dense_12372 = glam_release!(__active_12364_in_dense_12372, glam_args)
            __D_new_new_12365_size_12388 = glam_size(_D_new_new_12365, 0)
            __active_12364_stored_12389 = glam_nnz(_active_12364, __active_12364_nnz_count_12373, 0)
            _G_size_12390 = glam_size(G, 0)
            __D_new_new_12365_est_12392 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12365_use_dense_12387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_ee257467625545c09aaf805da9997e0a(__active_12364_stored_12389, _G_size_12390, _G_stored_12391, __D_new_new_12365_size_12388, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_est_12392, __D_new_new_12365_use_dense_12387)
            __D_new_new_12365_est_12392 = glam_release!(__D_new_new_12365_est_12392, glam_args)
            __D_new_new_12365_size_12388 = glam_release!(__D_new_new_12365_size_12388, glam_args)
            __active_12364_stored_12389 = glam_release!(__active_12364_stored_12389, glam_args)
            _G_size_12390 = glam_release!(_G_size_12390, glam_args)
            if __D_new_new_12365_use_dense_12387[]
                __D_new_new_12365_nnz_count_12386 = glam_release!(__D_new_new_12365_nnz_count_12386, glam_args)
                _D_new_new_12365 = glam_release!(_D_new_new_12365, glam_args)
                _D_new_new_12365 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12365_nnz_count_12386 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_nnz_count_12386, ) = kernel_a9ee00f0ed764244a05dcfbe676c05a5(_active_12364, G, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_prev_12363, _G_stored_12391, _G_stored_12400, D, _D_new_new_12365, __D_new_new_12365_nnz_count_12386, finch_size(_active_12364, 0), finch_size(G, 1))
                __D_new_new_12365_use_dense_12387 = glam_release!(__D_new_new_12365_use_dense_12387, glam_args)
                __D_new_new_12365_stored_12393 = glam_nnz(_D_new_new_12365, __D_new_new_12365_nnz_count_12386, 0)
                __D_new_new_12365_size_12394 = glam_size(_D_new_new_12365, 0)
                __D_new_new_12365_use_dense_12387 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12365_to_sparse_12395 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_to_sparse_12395, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_c3d0a88b9289441d9dfba6ca37578464(__D_new_new_12365_stored_12393, __D_new_new_12365_size_12394, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_use_dense_12387, __D_new_new_12365_to_sparse_12395)
                __D_new_new_12365_size_12394 = glam_release!(__D_new_new_12365_size_12394, glam_args)
                __D_new_new_12365_stored_12393 = glam_release!(__D_new_new_12365_stored_12393, glam_args)
                if __D_new_new_12365_to_sparse_12395[]
                    __D_new_new_12365_to_sparse_12395 = glam_release!(__D_new_new_12365_to_sparse_12395, glam_args)
                    __D_new_new_12365_alt_12383 = glam_release!(__D_new_new_12365_alt_12383, glam_args)
                    __D_new_new_12365_alt_12383 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12365, 0), ))
                    (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_741335dcd2a7490cad7a03a1ece4b773(_D_new_new_12365, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_alt_12383, finch_size(_D_new_new_12365, 0))
                else
                    __D_new_new_12365_to_sparse_12395 = glam_release!(__D_new_new_12365_to_sparse_12395, glam_args)
                end
            else
                __D_new_new_12365_alt_12383 = glam_release!(__D_new_new_12365_alt_12383, glam_args)
                __D_new_new_12365_alt_12383 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_8c3cb7b33fcc42b8b4564db8fe9d8500(_active_12364, G, __D_new_new_12365_use_dense_12387, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, D, __D_new_new_12365_alt_12383, finch_size(_active_12364, 0), finch_size(G, 1))
            end
            __D_new_new_12365_in_dense_12385 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_7af954d5919a4c05aaf4756e340af4b2(__D_new_new_12365_use_dense_12387, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_in_dense_12385)
            __D_new_new_12365_use_dense_12387 = glam_release!(__D_new_new_12365_use_dense_12387, glam_args)
        else
            __active_12364_in_dense_12372 = glam_release!(__active_12364_in_dense_12372, glam_args)
            __D_new_new_12365_size_12397 = glam_size(_D_new_new_12365, 0)
            ___active_12364_alt_12370_stored_12398 = glam_dimension_size(__active_12364_alt_12370, 0)
            _G_size_12399 = glam_size(G, 0)
            __D_new_new_12365_est_12401 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12365_use_dense_12396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12396, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_7e03afcfa30647ffb8c95373d40f0aef(___active_12364_alt_12370_stored_12398, _G_size_12399, _G_stored_12400, __D_new_new_12365_size_12397, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _active_12364, D, G, __D_new_new_12365_est_12401, __D_new_new_12365_use_dense_12396)
            ___active_12364_alt_12370_stored_12398 = glam_release!(___active_12364_alt_12370_stored_12398, glam_args)
            __D_new_new_12365_est_12401 = glam_release!(__D_new_new_12365_est_12401, glam_args)
            __D_new_new_12365_size_12397 = glam_release!(__D_new_new_12365_size_12397, glam_args)
            _G_size_12399 = glam_release!(_G_size_12399, glam_args)
            if __D_new_new_12365_use_dense_12396[]
                __D_new_new_12365_nnz_count_12386 = glam_release!(__D_new_new_12365_nnz_count_12386, glam_args)
                _D_new_new_12365 = glam_release!(_D_new_new_12365, glam_args)
                _D_new_new_12365 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12365_nnz_count_12386 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_nnz_count_12386, ) = kernel_443380320959440badb672644a13979e(__active_12364_alt_12370, G, __D_new_new_12365_alt_12383, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, _D_new_new_12365, __D_new_new_12365_nnz_count_12386, finch_size(__active_12364_alt_12370, 0), finch_size(G, 1))
                __D_new_new_12365_use_dense_12396 = glam_release!(__D_new_new_12365_use_dense_12396, glam_args)
                __D_new_new_12365_stored_12402 = glam_nnz(_D_new_new_12365, __D_new_new_12365_nnz_count_12386, 0)
                __D_new_new_12365_size_12403 = glam_size(_D_new_new_12365, 0)
                __D_new_new_12365_use_dense_12396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12365_to_sparse_12404 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_to_sparse_12404, __D_new_new_12365_use_dense_12396, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_c3d0a88b9289441d9dfba6ca37578464(__D_new_new_12365_stored_12402, __D_new_new_12365_size_12403, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_use_dense_12396, __D_new_new_12365_to_sparse_12404)
                __D_new_new_12365_size_12403 = glam_release!(__D_new_new_12365_size_12403, glam_args)
                __D_new_new_12365_stored_12402 = glam_release!(__D_new_new_12365_stored_12402, glam_args)
                if __D_new_new_12365_to_sparse_12404[]
                    __D_new_new_12365_to_sparse_12404 = glam_release!(__D_new_new_12365_to_sparse_12404, glam_args)
                    __D_new_new_12365_alt_12383 = glam_release!(__D_new_new_12365_alt_12383, glam_args)
                    __D_new_new_12365_alt_12383 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12365, 0), ))
                    (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12396, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_741335dcd2a7490cad7a03a1ece4b773(_D_new_new_12365, __D_new_new_12365_use_dense_12396, __active_12364_alt_12370, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_alt_12383, finch_size(_D_new_new_12365, 0))
                else
                    __D_new_new_12365_to_sparse_12404 = glam_release!(__D_new_new_12365_to_sparse_12404, glam_args)
                end
            else
                __D_new_new_12365_alt_12383 = glam_release!(__D_new_new_12365_alt_12383, glam_args)
                __D_new_new_12365_alt_12383 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12365_alt_12383, __D_new_new_12365_use_dense_12396, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_b85990804f234b5cb79f49a9bfcba137(__active_12364_alt_12370, G, __D_new_new_12365_use_dense_12396, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, __D_new_new_12365_alt_12383, finch_size(__active_12364_alt_12370, 0), finch_size(G, 1))
            end
            __D_new_new_12365_in_dense_12385 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_7af954d5919a4c05aaf4756e340af4b2(__D_new_new_12365_use_dense_12396, __D_new_new_12365_alt_12383, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __D_new_new_12365_in_dense_12385)
            __D_new_new_12365_use_dense_12396 = glam_release!(__D_new_new_12365_use_dense_12396, glam_args)
        end
        if __D_new_new_12365_in_dense_12385[]
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_68b1f5ab62e449988c64f758cc970ea1(D, _D_new_new_12365, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, G, finch_size(D, 0))
            __active_12364_size_12375 = glam_size(_active_12364, 0)
            _D_stored_12376 = glam_dimension_size(D, 0)
            __D_new_new_12365_stored_12377 = glam_nnz(_D_new_new_12365, __D_new_new_12365_nnz_count_12386, 0)
            __active_12364_est_12378 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12364_use_dense_12374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_585ecb5d19b14841be3eb32ecf21852c(_D_stored_12376, __D_new_new_12365_stored_12377, __active_12364_size_12375, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_est_12378, __active_12364_use_dense_12374)
            __D_new_new_12365_stored_12377 = glam_release!(__D_new_new_12365_stored_12377, glam_args)
            __active_12364_est_12378 = glam_release!(__active_12364_est_12378, glam_args)
            __active_12364_size_12375 = glam_release!(__active_12364_size_12375, glam_args)
            _D_stored_12376 = glam_release!(_D_stored_12376, glam_args)
            if __active_12364_use_dense_12374[]
                __active_12364_nnz_count_12373 = glam_release!(__active_12364_nnz_count_12373, glam_args)
                _active_12364 = glam_release!(_active_12364, glam_args)
                _active_12364 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_12365, 0), ))
                __active_12364_nnz_count_12373 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_nnz_count_12373, ) = kernel_02c8b64b016f4e9aafc7f3effef3ff74(_D_new_new_12365, _D_prev_12363, D, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _G_stored_12391, _G_stored_12400, G, _active_12364, __active_12364_nnz_count_12373, finch_size(_D_new_new_12365, 0))
                __active_12364_use_dense_12374 = glam_release!(__active_12364_use_dense_12374, glam_args)
                __active_12364_stored_12379 = glam_nnz(_active_12364, __active_12364_nnz_count_12373, 0)
                __active_12364_size_12380 = glam_size(_active_12364, 0)
                __active_12364_use_dense_12374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12364_to_sparse_12381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_to_sparse_12381, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_ac37dce2c77048c8ad1a526c96454452(__active_12364_stored_12379, __active_12364_size_12380, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_use_dense_12374, __active_12364_to_sparse_12381)
                __active_12364_size_12380 = glam_release!(__active_12364_size_12380, glam_args)
                __active_12364_stored_12379 = glam_release!(__active_12364_stored_12379, glam_args)
                if __active_12364_to_sparse_12381[]
                    __active_12364_to_sparse_12381 = glam_release!(__active_12364_to_sparse_12381, glam_args)
                    __active_12364_alt_12370 = glam_release!(__active_12364_alt_12370, glam_args)
                    __active_12364_alt_12370 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12364, 0), ))
                    (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(_active_12364, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, D, G, __active_12364_alt_12370, finch_size(_active_12364, 0))
                else
                    __active_12364_to_sparse_12381 = glam_release!(__active_12364_to_sparse_12381, glam_args)
                end
            else
                __active_12364_alt_12370 = glam_release!(__active_12364_alt_12370, glam_args)
                __active_12364_alt_12370 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12365, 0), ))
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_351d9843e1594943a0e567633ce49560(_D_new_new_12365, _D_prev_12363, D, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_use_dense_12374, _G_stored_12391, _G_stored_12400, _active_12364, G, __active_12364_alt_12370, finch_size(_D_new_new_12365, 0))
            end
        else
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_e0a45929105d42c3a1175fea6c9454e1(D, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, G, finch_size(D, 0))
            __active_12364_size_12375 = glam_size(_active_12364, 0)
            _D_stored_12376 = glam_dimension_size(D, 0)
            __D_new_new_12365_stored_12377 = glam_dimension_size(__D_new_new_12365_alt_12383, 0)
            __active_12364_est_12378 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12364_use_dense_12374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_585ecb5d19b14841be3eb32ecf21852c(_D_stored_12376, __D_new_new_12365_stored_12377, __active_12364_size_12375, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_est_12378, __active_12364_use_dense_12374)
            __D_new_new_12365_stored_12377 = glam_release!(__D_new_new_12365_stored_12377, glam_args)
            __active_12364_est_12378 = glam_release!(__active_12364_est_12378, glam_args)
            __active_12364_size_12375 = glam_release!(__active_12364_size_12375, glam_args)
            _D_stored_12376 = glam_release!(_D_stored_12376, glam_args)
            if __active_12364_use_dense_12374[]
                __active_12364_nnz_count_12373 = glam_release!(__active_12364_nnz_count_12373, glam_args)
                _active_12364 = glam_release!(_active_12364, glam_args)
                _active_12364 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_12365_alt_12383, 0), ))
                __active_12364_nnz_count_12373 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_nnz_count_12373, ) = kernel_5cf13c1438854662aa09f68386a4d9d0(__D_new_new_12365_alt_12383, _D_prev_12363, D, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _G_stored_12391, _G_stored_12400, G, _active_12364, __active_12364_nnz_count_12373, finch_size(__D_new_new_12365_alt_12383, 0))
                __active_12364_use_dense_12374 = glam_release!(__active_12364_use_dense_12374, glam_args)
                __active_12364_stored_12379 = glam_nnz(_active_12364, __active_12364_nnz_count_12373, 0)
                __active_12364_size_12380 = glam_size(_active_12364, 0)
                __active_12364_use_dense_12374 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12364_to_sparse_12381 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_to_sparse_12381, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_ac37dce2c77048c8ad1a526c96454452(__active_12364_stored_12379, __active_12364_size_12380, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_use_dense_12374, __active_12364_to_sparse_12381)
                __active_12364_size_12380 = glam_release!(__active_12364_size_12380, glam_args)
                __active_12364_stored_12379 = glam_release!(__active_12364_stored_12379, glam_args)
                if __active_12364_to_sparse_12381[]
                    __active_12364_to_sparse_12381 = glam_release!(__active_12364_to_sparse_12381, glam_args)
                    __active_12364_alt_12370 = glam_release!(__active_12364_alt_12370, glam_args)
                    __active_12364_alt_12370 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12364, 0), ))
                    (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_c05d8ab14dd248c3b8fb9e7c976d00bf(_active_12364, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, D, G, __active_12364_alt_12370, finch_size(_active_12364, 0))
                else
                    __active_12364_to_sparse_12381 = glam_release!(__active_12364_to_sparse_12381, glam_args)
                end
            else
                __active_12364_alt_12370 = glam_release!(__active_12364_alt_12370, glam_args)
                __active_12364_alt_12370 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_12365_alt_12383, 0), ))
                (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_186e0d1967c74b44b218af0aace625ff(__D_new_new_12365_alt_12383, _D_prev_12363, D, __D_new_new_12365_in_dense_12385, __active_12364_use_dense_12374, _D_new_new_12365, _G_stored_12391, _G_stored_12400, _active_12364, G, __active_12364_alt_12370, finch_size(__D_new_new_12365_alt_12383, 0))
            end
        end
        __active_12364_in_dense_12372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_in_dense_12372, __active_12364_use_dense_12374, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, ) = kernel_a77856f88e874705a3d409a219406c49(__active_12364_use_dense_12374, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, D, G, __active_12364_in_dense_12372)
        if __active_12364_use_dense_12374[]
            __active_12364_use_dense_12374 = glam_release!(__active_12364_use_dense_12374, glam_args)
            _changed_12366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, _changed_12366, D, G, ) = kernel_9d9b64fde6cb4bd5a15596883bfc5705(_active_12364, D, _D_prev_12363, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _G_stored_12391, _G_stored_12400, G, _changed_12366, finch_size(_active_12364, 0))
        else
            __active_12364_use_dense_12374 = glam_release!(__active_12364_use_dense_12374, glam_args)
            _changed_12366 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_alt_12370, __active_12364_in_dense_12372, _D_new_new_12365, _D_prev_12363, _G_stored_12391, _G_stored_12400, _active_12364, _changed_12366, D, G, ) = kernel_ee55fdc514ba4668998d6fdc282c6b11(__active_12364_alt_12370, D, _D_prev_12363, __D_new_new_12365_alt_12383, __D_new_new_12365_in_dense_12385, __active_12364_in_dense_12372, _D_new_new_12365, _G_stored_12391, _G_stored_12400, _active_12364, G, _changed_12366, finch_size(__active_12364_alt_12370, 0))
        end
    end
    _changed_12366 = glam_release!(_changed_12366, glam_args)
    __active_12364_in_alt_12382 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12365_in_dense_12385, __active_12364_in_alt_12382, D, ) = kernel_927b635ace0041b7aaa326461cd06942(__active_12364_in_dense_12372, __D_new_new_12365_in_dense_12385, D, __active_12364_in_alt_12382)
    __D_new_new_12365_alt_12383 = glam_release!(__D_new_new_12365_alt_12383, glam_args)
    __D_new_new_12365_nnz_count_12386 = glam_release!(__D_new_new_12365_nnz_count_12386, glam_args)
    __active_12364_alt_12370 = glam_release!(__active_12364_alt_12370, glam_args)
    __active_12364_in_dense_12372 = glam_release!(__active_12364_in_dense_12372, glam_args)
    __active_12364_nnz_count_12373 = glam_release!(__active_12364_nnz_count_12373, glam_args)
    _D_new_new_12365 = glam_release!(_D_new_new_12365, glam_args)
    _D_prev_12363 = glam_release!(_D_prev_12363, glam_args)
    _G_stored_12391 = glam_release!(_G_stored_12391, glam_args)
    _G_stored_12400 = glam_release!(_G_stored_12400, glam_args)
    _active_12364 = glam_release!(_active_12364, glam_args)
    if __active_12364_in_alt_12382[]
        __active_12364_in_alt_12382 = glam_release!(__active_12364_in_alt_12382, glam_args)
    else
        __active_12364_in_alt_12382 = glam_release!(__active_12364_in_alt_12382, glam_args)
    end
    __D_new_new_12365_in_alt_12405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12365_in_alt_12405, D, ) = kernel_b8c54f2987a44f59bb8f85f029d197e2(__D_new_new_12365_in_dense_12385, D, __D_new_new_12365_in_alt_12405)
    __D_new_new_12365_in_dense_12385 = glam_release!(__D_new_new_12365_in_dense_12385, glam_args)
    if __D_new_new_12365_in_alt_12405[]
        __D_new_new_12365_in_alt_12405 = glam_release!(__D_new_new_12365_in_alt_12405, glam_args)
    else
        __D_new_new_12365_in_alt_12405 = glam_release!(__D_new_new_12365_in_alt_12405, glam_args)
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
