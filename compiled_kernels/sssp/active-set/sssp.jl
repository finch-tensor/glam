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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12500_nnz_count#12509 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#12499, #active#12500, D, D_new, G, ##active#12500_nnz_count#12509
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_cf522e3fe11b4013aef48d6f97ad9203_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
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

function kernel_cf522e3fe11b4013aef48d6f97ad9203(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_cf522e3fe11b4013aef48d6f97ad9203_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, v7)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#12501, #D_prev#12499, #active#12500, #changed#12502, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9da2961818c442129b1e88131104bb2f_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_9da2961818c442129b1e88131104bb2f(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_9da2961818c442129b1e88131104bb2f_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 2
# arguments: ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12502 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12500_alt#12506, ##active#12500_in_dense#12508, #D_new_new#12501, #D_prev#12499, #active#12500, #changed#12502, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_af22e2e12f6441e5be1a1f53818f8e41_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_af22e2e12f6441e5be1a1f53818f8e41(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_af22e2e12f6441e5be1a1f53818f8e41_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 3
# arguments: ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12502 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_in_dense#12508, #D_new_new#12501, #D_prev#12499, #active#12500, #changed#12502, D, G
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
    Finch.@finch_kernel function kernel_d775da8e6bf14bb7a271f006b00b8e8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_d775da8e6bf14bb7a271f006b00b8e8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_d775da8e6bf14bb7a271f006b00b8e8c_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: ##active#12500_stored#12525 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12526 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_size#12524 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_est#12528 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_use_dense#12523 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12523, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_4c68e2e2f7084ca08e17dceb02b55a67_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_4c68e2e2f7084ca08e17dceb02b55a67(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4c68e2e2f7084ca08e17dceb02b55a67_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_nnz_count#12522 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12501_alt#12519, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G, ##D_new_new#12501_nnz_count#12522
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
    Finch.@finch_kernel function kernel_35055635c23647ce956052665d4ebd77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_35055635c23647ce956052665d4ebd77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_35055635c23647ce956052665d4ebd77_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 6
# arguments: ##D_new_new#12501_stored#12529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_size#12530 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_use_dense#12523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_to_sparse#12531 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_to_sparse#12531, ##D_new_new#12501_use_dense#12523, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_99576399e09642b18d3adb54ce942cb7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_99576399e09642b18d3adb54ce942cb7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_99576399e09642b18d3adb54ce942cb7_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_use_dense#12523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12523, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_41e2fce8d2af49fbad3b539a47db59ce_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_41e2fce8d2af49fbad3b539a47db59ce(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_41e2fce8d2af49fbad3b539a47db59ce_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 8
# arguments: #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_use_dense#12523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12523, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_b3ec314e4d974dacb50ba27306486f7e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_b3ec314e4d974dacb50ba27306486f7e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_b3ec314e4d974dacb50ba27306486f7e_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: ##D_new_new#12501_use_dense#12523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_878e561626df4f989d4df1843c005167_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_878e561626df4f989d4df1843c005167(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_878e561626df4f989d4df1843c005167_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 10
# arguments: ###active#12500_alt#12506_stored#12534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12535 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_size#12533 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_est#12537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_use_dense#12532 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12532, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_521c07e36730448181fb7dbb4ef4f61e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_521c07e36730448181fb7dbb4ef4f61e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_521c07e36730448181fb7dbb4ef4f61e_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_nnz_count#12522 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12501_alt#12519, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G, ##D_new_new#12501_nnz_count#12522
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
    Finch.@finch_kernel function kernel_c5d36496490142d8a19f4edb0e8c8af0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_c5d36496490142d8a19f4edb0e8c8af0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_c5d36496490142d8a19f4edb0e8c8af0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 12
# arguments: ##D_new_new#12501_stored#12538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_size#12539 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_use_dense#12532 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_to_sparse#12540 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_to_sparse#12540, ##D_new_new#12501_use_dense#12532, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_99576399e09642b18d3adb54ce942cb7

# block kernel 13
# arguments: #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_use_dense#12532 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12532, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_41e2fce8d2af49fbad3b539a47db59ce

# block kernel 14
# arguments: ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_use_dense#12532 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_use_dense#12532, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 15
# arguments: ##D_new_new#12501_use_dense#12532 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_878e561626df4f989d4df1843c005167

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_ea0d70c35a5f4abda974c64f1cb07286_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_ea0d70c35a5f4abda974c64f1cb07286(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_ea0d70c35a5f4abda974c64f1cb07286_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 17
# arguments: #D_stored#12512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_stored#12513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_size#12511 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_est#12514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_e15166cd3970485388941d326e5444a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_e15166cd3970485388941d326e5444a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_e15166cd3970485388941d326e5444a3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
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
# arguments: #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12500_nnz_count#12509 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G, ##active#12500_nnz_count#12509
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
    Finch.@finch_kernel function kernel_5c05a365c7ce463eb649a4de32f2f2ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_5c05a365c7ce463eb649a4de32f2f2ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_5c05a365c7ce463eb649a4de32f2f2ae_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 19
# arguments: ##active#12500_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_size#12516 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_to_sparse#12517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_to_sparse#12517, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_e2975d914b7744f9a41cafe513de9a76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_e2975d914b7744f9a41cafe513de9a76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_e2975d914b7744f9a41cafe513de9a76_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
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
# arguments: #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_f4ba2b8f26e943beb2a3b02529c24f77_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_f4ba2b8f26e943beb2a3b02529c24f77(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_f4ba2b8f26e943beb2a3b02529c24f77_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 21
# arguments: #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_696a6db30b4b43d1abd1587e9bcfa6d7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_696a6db30b4b43d1abd1587e9bcfa6d7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_696a6db30b4b43d1abd1587e9bcfa6d7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_4571e58cdc9d4a89bee4766a28cb9b75_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_4571e58cdc9d4a89bee4766a28cb9b75(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_4571e58cdc9d4a89bee4766a28cb9b75_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_stored#12512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12501_stored#12513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_size#12511 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_est#12514 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_e15166cd3970485388941d326e5444a3

# block kernel 24
# arguments: ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12500_nnz_count#12509 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G, ##active#12500_nnz_count#12509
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
    Finch.@finch_kernel function kernel_8fe84a7fb4b3485ea8a2f538aaf080b5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_8fe84a7fb4b3485ea8a2f538aaf080b5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_8fe84a7fb4b3485ea8a2f538aaf080b5_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 25
# arguments: ##active#12500_stored#12515 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12500_size#12516 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_to_sparse#12517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_to_sparse#12517, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_e2975d914b7744f9a41cafe513de9a76

# block kernel 26
# arguments: #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
# reuses kernel_f4ba2b8f26e943beb2a3b02529c24f77

# block kernel 27
# arguments: ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_9307198a2c994de2815f5bcae5611aaf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_9307198a2c994de2815f5bcae5611aaf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9307198a2c994de2815f5bcae5611aaf_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 28
# arguments: ##active#12500_use_dense#12510 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_in_dense#12508, ##active#12500_use_dense#12510, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, D, G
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
    Finch.@finch_kernel function kernel_3dceda4522684854b6fec3c7eed73efd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3dceda4522684854b6fec3c7eed73efd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_3dceda4522684854b6fec3c7eed73efd_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 29
# arguments: #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_in_dense#12508, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, #changed#12502, D, G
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
    Finch.@finch_kernel function kernel_a0c86aa1cfd64c2486cdcb458433d242_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_a0c86aa1cfd64c2486cdcb458433d242(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_a0c86aa1cfd64c2486cdcb458433d242_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 30
# arguments: ##active#12500_alt#12506 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12499 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_alt#12519 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12501 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12500 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_alt#12519, ##D_new_new#12501_in_dense#12521, ##active#12500_alt#12506, ##active#12500_in_dense#12508, #D_new_new#12501, #D_prev#12499, #G_stored#12527, #G_stored#12536, #active#12500, #changed#12502, D, G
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
    Finch.@finch_kernel function kernel_75c78c709fc94cdfb56f3d84508fb1a9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_75c78c709fc94cdfb56f3d84508fb1a9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_75c78c709fc94cdfb56f3d84508fb1a9_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#12500_in_dense#12508 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12500_in_alt#12518 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_in_dense#12521, ##active#12500_in_alt#12518, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_47018474b480470796f243ae82da8b0e_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_47018474b480470796f243ae82da8b0e(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_47018474b480470796f243ae82da8b0e_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 32
# arguments: ##D_new_new#12501_in_dense#12521 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12501_in_alt#12541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12501_in_alt#12541, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_d7773d2bf98747289eb64dad3008eb81_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_d7773d2bf98747289eb64dad3008eb81(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_d7773d2bf98747289eb64dad3008eb81_scalars(glam_s_v0, v1, glam_s_v2)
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
    local nG0, D, D_new, _active_12500, _D_prev_12499, __active_12500_nnz_count_12509, _init_arg_12505, _D_new_new_12501, __D_new_new_12501_nnz_count_12522, _changed_12502, _init_arg_12507, __active_12500_alt_12506, __active_12500_in_dense_12508, _init_arg_12520, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, _G_stored_12527, _G_stored_12536, __D_new_new_12501_size_12524, __active_12500_stored_12525, _G_size_12526, __D_new_new_12501_est_12528, __D_new_new_12501_use_dense_12523, __D_new_new_12501_stored_12529, __D_new_new_12501_size_12530, __D_new_new_12501_to_sparse_12531, __D_new_new_12501_size_12533, ___active_12500_alt_12506_stored_12534, _G_size_12535, __D_new_new_12501_est_12537, __D_new_new_12501_use_dense_12532, __D_new_new_12501_stored_12538, __D_new_new_12501_size_12539, __D_new_new_12501_to_sparse_12540, __active_12500_size_12511, _D_stored_12512, __D_new_new_12501_stored_12513, __active_12500_est_12514, __active_12500_use_dense_12510, __active_12500_stored_12515, __active_12500_size_12516, __active_12500_to_sparse_12517, __active_12500_in_alt_12518, __D_new_new_12501_in_alt_12541
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _active_12500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    _D_prev_12499 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    __active_12500_nnz_count_12509 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_D_prev_12499, _active_12500, D, D_new, G, __active_12500_nnz_count_12509, ) = kernel_cf522e3fe11b4013aef48d6f97ad9203(D, source, D_new, G, _active_12500, _D_prev_12499, __active_12500_nnz_count_12509, finch_size(D, 0))
    _init_arg_12505 = glam_size(D_new, 0)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_12501 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12505[]))), Int(_init_arg_12505[])))
    _init_arg_12505 = glam_release!(_init_arg_12505, glam_args)
    __D_new_new_12501_nnz_count_12522 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_12502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_12501, _D_prev_12499, _active_12500, _changed_12502, D, G, ) = kernel_9da2961818c442129b1e88131104bb2f(_D_new_new_12501, _D_prev_12499, _active_12500, D, G, _changed_12502)
    _init_arg_12507 = glam_size(_active_12500, 0)
    __active_12500_alt_12506 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12507[]))), Int(_init_arg_12507[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12507[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12507 = glam_release!(_init_arg_12507, glam_args)
    __active_12500_in_dense_12508 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _D_prev_12499, _active_12500, _changed_12502, D, G, ) = kernel_af22e2e12f6441e5be1a1f53818f8e41(__active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _active_12500, _changed_12502, D, G, __active_12500_in_dense_12508)
    _init_arg_12520 = glam_size(_D_new_new_12501, 0)
    __D_new_new_12501_alt_12519 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12520[]))), Int(_init_arg_12520[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12520[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12520 = glam_release!(_init_arg_12520, glam_args)
    __D_new_new_12501_in_dense_12521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _D_prev_12499, _active_12500, _changed_12502, D, G, ) = kernel_d775da8e6bf14bb7a271f006b00b8e8c(__D_new_new_12501_alt_12519, __active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _D_prev_12499, _active_12500, _changed_12502, D, G, __D_new_new_12501_in_dense_12521)
    _G_stored_12527 = glam_dimension_size(G, 1)
    _G_stored_12536 = glam_dimension_size(G, 1)
    while _changed_12502[]
        _changed_12502 = glam_release!(_changed_12502, glam_args)
        __D_new_new_12501_in_dense_12521 = glam_release!(__D_new_new_12501_in_dense_12521, glam_args)
        if __active_12500_in_dense_12508[]
            __active_12500_in_dense_12508 = glam_release!(__active_12500_in_dense_12508, glam_args)
            __D_new_new_12501_size_12524 = glam_size(_D_new_new_12501, 0)
            __active_12500_stored_12525 = glam_nnz(_active_12500, __active_12500_nnz_count_12509, 0)
            _G_size_12526 = glam_size(G, 0)
            __D_new_new_12501_est_12528 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12501_use_dense_12523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_4c68e2e2f7084ca08e17dceb02b55a67(__active_12500_stored_12525, _G_size_12526, _G_stored_12527, __D_new_new_12501_size_12524, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_est_12528, __D_new_new_12501_use_dense_12523)
            __D_new_new_12501_est_12528 = glam_release!(__D_new_new_12501_est_12528, glam_args)
            __D_new_new_12501_size_12524 = glam_release!(__D_new_new_12501_size_12524, glam_args)
            __active_12500_stored_12525 = glam_release!(__active_12500_stored_12525, glam_args)
            _G_size_12526 = glam_release!(_G_size_12526, glam_args)
            if __D_new_new_12501_use_dense_12523[]
                __D_new_new_12501_nnz_count_12522 = glam_release!(__D_new_new_12501_nnz_count_12522, glam_args)
                _D_new_new_12501 = glam_release!(_D_new_new_12501, glam_args)
                _D_new_new_12501 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12501_nnz_count_12522 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_nnz_count_12522, ) = kernel_35055635c23647ce956052665d4ebd77(_active_12500, G, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_prev_12499, _G_stored_12527, _G_stored_12536, D, _D_new_new_12501, __D_new_new_12501_nnz_count_12522, finch_size(_active_12500, 0), finch_size(G, 1))
                __D_new_new_12501_use_dense_12523 = glam_release!(__D_new_new_12501_use_dense_12523, glam_args)
                __D_new_new_12501_stored_12529 = glam_nnz(_D_new_new_12501, __D_new_new_12501_nnz_count_12522, 0)
                __D_new_new_12501_size_12530 = glam_size(_D_new_new_12501, 0)
                __D_new_new_12501_use_dense_12523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12501_to_sparse_12531 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_to_sparse_12531, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_99576399e09642b18d3adb54ce942cb7(__D_new_new_12501_stored_12529, __D_new_new_12501_size_12530, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_use_dense_12523, __D_new_new_12501_to_sparse_12531)
                __D_new_new_12501_size_12530 = glam_release!(__D_new_new_12501_size_12530, glam_args)
                __D_new_new_12501_stored_12529 = glam_release!(__D_new_new_12501_stored_12529, glam_args)
                if __D_new_new_12501_to_sparse_12531[]
                    __D_new_new_12501_to_sparse_12531 = glam_release!(__D_new_new_12501_to_sparse_12531, glam_args)
                    __D_new_new_12501_alt_12519 = glam_release!(__D_new_new_12501_alt_12519, glam_args)
                    __D_new_new_12501_alt_12519 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12501, 0), ))
                    (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_41e2fce8d2af49fbad3b539a47db59ce(_D_new_new_12501, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_alt_12519, finch_size(_D_new_new_12501, 0))
                else
                    __D_new_new_12501_to_sparse_12531 = glam_release!(__D_new_new_12501_to_sparse_12531, glam_args)
                end
            else
                __D_new_new_12501_alt_12519 = glam_release!(__D_new_new_12501_alt_12519, glam_args)
                __D_new_new_12501_alt_12519 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_b3ec314e4d974dacb50ba27306486f7e(_active_12500, G, __D_new_new_12501_use_dense_12523, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, D, __D_new_new_12501_alt_12519, finch_size(_active_12500, 0), finch_size(G, 1))
            end
            __D_new_new_12501_in_dense_12521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_878e561626df4f989d4df1843c005167(__D_new_new_12501_use_dense_12523, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_in_dense_12521)
            __D_new_new_12501_use_dense_12523 = glam_release!(__D_new_new_12501_use_dense_12523, glam_args)
        else
            __active_12500_in_dense_12508 = glam_release!(__active_12500_in_dense_12508, glam_args)
            __D_new_new_12501_size_12533 = glam_size(_D_new_new_12501, 0)
            ___active_12500_alt_12506_stored_12534 = glam_dimension_size(__active_12500_alt_12506, 0)
            _G_size_12535 = glam_size(G, 0)
            __D_new_new_12501_est_12537 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12501_use_dense_12532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12532, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_521c07e36730448181fb7dbb4ef4f61e(___active_12500_alt_12506_stored_12534, _G_size_12535, _G_stored_12536, __D_new_new_12501_size_12533, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _active_12500, D, G, __D_new_new_12501_est_12537, __D_new_new_12501_use_dense_12532)
            ___active_12500_alt_12506_stored_12534 = glam_release!(___active_12500_alt_12506_stored_12534, glam_args)
            __D_new_new_12501_est_12537 = glam_release!(__D_new_new_12501_est_12537, glam_args)
            __D_new_new_12501_size_12533 = glam_release!(__D_new_new_12501_size_12533, glam_args)
            _G_size_12535 = glam_release!(_G_size_12535, glam_args)
            if __D_new_new_12501_use_dense_12532[]
                __D_new_new_12501_nnz_count_12522 = glam_release!(__D_new_new_12501_nnz_count_12522, glam_args)
                _D_new_new_12501 = glam_release!(_D_new_new_12501, glam_args)
                _D_new_new_12501 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12501_nnz_count_12522 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_nnz_count_12522, ) = kernel_c5d36496490142d8a19f4edb0e8c8af0(__active_12500_alt_12506, G, __D_new_new_12501_alt_12519, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, _D_new_new_12501, __D_new_new_12501_nnz_count_12522, finch_size(__active_12500_alt_12506, 0), finch_size(G, 1))
                __D_new_new_12501_use_dense_12532 = glam_release!(__D_new_new_12501_use_dense_12532, glam_args)
                __D_new_new_12501_stored_12538 = glam_nnz(_D_new_new_12501, __D_new_new_12501_nnz_count_12522, 0)
                __D_new_new_12501_size_12539 = glam_size(_D_new_new_12501, 0)
                __D_new_new_12501_use_dense_12532 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12501_to_sparse_12540 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_to_sparse_12540, __D_new_new_12501_use_dense_12532, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_99576399e09642b18d3adb54ce942cb7(__D_new_new_12501_stored_12538, __D_new_new_12501_size_12539, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_use_dense_12532, __D_new_new_12501_to_sparse_12540)
                __D_new_new_12501_size_12539 = glam_release!(__D_new_new_12501_size_12539, glam_args)
                __D_new_new_12501_stored_12538 = glam_release!(__D_new_new_12501_stored_12538, glam_args)
                if __D_new_new_12501_to_sparse_12540[]
                    __D_new_new_12501_to_sparse_12540 = glam_release!(__D_new_new_12501_to_sparse_12540, glam_args)
                    __D_new_new_12501_alt_12519 = glam_release!(__D_new_new_12501_alt_12519, glam_args)
                    __D_new_new_12501_alt_12519 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12501, 0), ))
                    (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12532, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_41e2fce8d2af49fbad3b539a47db59ce(_D_new_new_12501, __D_new_new_12501_use_dense_12532, __active_12500_alt_12506, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_alt_12519, finch_size(_D_new_new_12501, 0))
                else
                    __D_new_new_12501_to_sparse_12540 = glam_release!(__D_new_new_12501_to_sparse_12540, glam_args)
                end
            else
                __D_new_new_12501_alt_12519 = glam_release!(__D_new_new_12501_alt_12519, glam_args)
                __D_new_new_12501_alt_12519 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12501_alt_12519, __D_new_new_12501_use_dense_12532, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_f2cc6015e09c4c88a8b3d87edb7f0a9d(__active_12500_alt_12506, G, __D_new_new_12501_use_dense_12532, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, __D_new_new_12501_alt_12519, finch_size(__active_12500_alt_12506, 0), finch_size(G, 1))
            end
            __D_new_new_12501_in_dense_12521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_878e561626df4f989d4df1843c005167(__D_new_new_12501_use_dense_12532, __D_new_new_12501_alt_12519, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __D_new_new_12501_in_dense_12521)
            __D_new_new_12501_use_dense_12532 = glam_release!(__D_new_new_12501_use_dense_12532, glam_args)
        end
        if __D_new_new_12501_in_dense_12521[]
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_ea0d70c35a5f4abda974c64f1cb07286(D, _D_new_new_12501, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, G, finch_size(D, 0))
            __active_12500_size_12511 = glam_size(_active_12500, 0)
            _D_stored_12512 = glam_dimension_size(D, 0)
            __D_new_new_12501_stored_12513 = glam_nnz(_D_new_new_12501, __D_new_new_12501_nnz_count_12522, 0)
            __active_12500_est_12514 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12500_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_e15166cd3970485388941d326e5444a3(_D_stored_12512, __D_new_new_12501_stored_12513, __active_12500_size_12511, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_est_12514, __active_12500_use_dense_12510)
            __D_new_new_12501_stored_12513 = glam_release!(__D_new_new_12501_stored_12513, glam_args)
            __active_12500_est_12514 = glam_release!(__active_12500_est_12514, glam_args)
            __active_12500_size_12511 = glam_release!(__active_12500_size_12511, glam_args)
            _D_stored_12512 = glam_release!(_D_stored_12512, glam_args)
            if __active_12500_use_dense_12510[]
                __active_12500_nnz_count_12509 = glam_release!(__active_12500_nnz_count_12509, glam_args)
                _active_12500 = glam_release!(_active_12500, glam_args)
                _active_12500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_12501, 0), ))
                __active_12500_nnz_count_12509 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_nnz_count_12509, ) = kernel_5c05a365c7ce463eb649a4de32f2f2ae(_D_new_new_12501, _D_prev_12499, D, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _G_stored_12527, _G_stored_12536, G, _active_12500, __active_12500_nnz_count_12509, finch_size(_D_new_new_12501, 0))
                __active_12500_use_dense_12510 = glam_release!(__active_12500_use_dense_12510, glam_args)
                __active_12500_stored_12515 = glam_nnz(_active_12500, __active_12500_nnz_count_12509, 0)
                __active_12500_size_12516 = glam_size(_active_12500, 0)
                __active_12500_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12500_to_sparse_12517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_to_sparse_12517, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_e2975d914b7744f9a41cafe513de9a76(__active_12500_stored_12515, __active_12500_size_12516, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_use_dense_12510, __active_12500_to_sparse_12517)
                __active_12500_size_12516 = glam_release!(__active_12500_size_12516, glam_args)
                __active_12500_stored_12515 = glam_release!(__active_12500_stored_12515, glam_args)
                if __active_12500_to_sparse_12517[]
                    __active_12500_to_sparse_12517 = glam_release!(__active_12500_to_sparse_12517, glam_args)
                    __active_12500_alt_12506 = glam_release!(__active_12500_alt_12506, glam_args)
                    __active_12500_alt_12506 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12500, 0), ))
                    (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_f4ba2b8f26e943beb2a3b02529c24f77(_active_12500, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, D, G, __active_12500_alt_12506, finch_size(_active_12500, 0))
                else
                    __active_12500_to_sparse_12517 = glam_release!(__active_12500_to_sparse_12517, glam_args)
                end
            else
                __active_12500_alt_12506 = glam_release!(__active_12500_alt_12506, glam_args)
                __active_12500_alt_12506 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12501, 0), ))
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_696a6db30b4b43d1abd1587e9bcfa6d7(_D_new_new_12501, _D_prev_12499, D, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_use_dense_12510, _G_stored_12527, _G_stored_12536, _active_12500, G, __active_12500_alt_12506, finch_size(_D_new_new_12501, 0))
            end
        else
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_4571e58cdc9d4a89bee4766a28cb9b75(D, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, G, finch_size(D, 0))
            __active_12500_size_12511 = glam_size(_active_12500, 0)
            _D_stored_12512 = glam_dimension_size(D, 0)
            __D_new_new_12501_stored_12513 = glam_dimension_size(__D_new_new_12501_alt_12519, 0)
            __active_12500_est_12514 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12500_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_e15166cd3970485388941d326e5444a3(_D_stored_12512, __D_new_new_12501_stored_12513, __active_12500_size_12511, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_est_12514, __active_12500_use_dense_12510)
            __D_new_new_12501_stored_12513 = glam_release!(__D_new_new_12501_stored_12513, glam_args)
            __active_12500_est_12514 = glam_release!(__active_12500_est_12514, glam_args)
            __active_12500_size_12511 = glam_release!(__active_12500_size_12511, glam_args)
            _D_stored_12512 = glam_release!(_D_stored_12512, glam_args)
            if __active_12500_use_dense_12510[]
                __active_12500_nnz_count_12509 = glam_release!(__active_12500_nnz_count_12509, glam_args)
                _active_12500 = glam_release!(_active_12500, glam_args)
                _active_12500 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_12501_alt_12519, 0), ))
                __active_12500_nnz_count_12509 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_nnz_count_12509, ) = kernel_8fe84a7fb4b3485ea8a2f538aaf080b5(__D_new_new_12501_alt_12519, _D_prev_12499, D, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _G_stored_12527, _G_stored_12536, G, _active_12500, __active_12500_nnz_count_12509, finch_size(__D_new_new_12501_alt_12519, 0))
                __active_12500_use_dense_12510 = glam_release!(__active_12500_use_dense_12510, glam_args)
                __active_12500_stored_12515 = glam_nnz(_active_12500, __active_12500_nnz_count_12509, 0)
                __active_12500_size_12516 = glam_size(_active_12500, 0)
                __active_12500_use_dense_12510 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12500_to_sparse_12517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_to_sparse_12517, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_e2975d914b7744f9a41cafe513de9a76(__active_12500_stored_12515, __active_12500_size_12516, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_use_dense_12510, __active_12500_to_sparse_12517)
                __active_12500_size_12516 = glam_release!(__active_12500_size_12516, glam_args)
                __active_12500_stored_12515 = glam_release!(__active_12500_stored_12515, glam_args)
                if __active_12500_to_sparse_12517[]
                    __active_12500_to_sparse_12517 = glam_release!(__active_12500_to_sparse_12517, glam_args)
                    __active_12500_alt_12506 = glam_release!(__active_12500_alt_12506, glam_args)
                    __active_12500_alt_12506 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12500, 0), ))
                    (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_f4ba2b8f26e943beb2a3b02529c24f77(_active_12500, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, D, G, __active_12500_alt_12506, finch_size(_active_12500, 0))
                else
                    __active_12500_to_sparse_12517 = glam_release!(__active_12500_to_sparse_12517, glam_args)
                end
            else
                __active_12500_alt_12506 = glam_release!(__active_12500_alt_12506, glam_args)
                __active_12500_alt_12506 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_12501_alt_12519, 0), ))
                (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_9307198a2c994de2815f5bcae5611aaf(__D_new_new_12501_alt_12519, _D_prev_12499, D, __D_new_new_12501_in_dense_12521, __active_12500_use_dense_12510, _D_new_new_12501, _G_stored_12527, _G_stored_12536, _active_12500, G, __active_12500_alt_12506, finch_size(__D_new_new_12501_alt_12519, 0))
            end
        end
        __active_12500_in_dense_12508 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_in_dense_12508, __active_12500_use_dense_12510, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, ) = kernel_3dceda4522684854b6fec3c7eed73efd(__active_12500_use_dense_12510, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, D, G, __active_12500_in_dense_12508)
        if __active_12500_use_dense_12510[]
            __active_12500_use_dense_12510 = glam_release!(__active_12500_use_dense_12510, glam_args)
            _changed_12502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, _changed_12502, D, G, ) = kernel_a0c86aa1cfd64c2486cdcb458433d242(_active_12500, D, _D_prev_12499, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _G_stored_12527, _G_stored_12536, G, _changed_12502, finch_size(_active_12500, 0))
        else
            __active_12500_use_dense_12510 = glam_release!(__active_12500_use_dense_12510, glam_args)
            _changed_12502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_alt_12506, __active_12500_in_dense_12508, _D_new_new_12501, _D_prev_12499, _G_stored_12527, _G_stored_12536, _active_12500, _changed_12502, D, G, ) = kernel_75c78c709fc94cdfb56f3d84508fb1a9(__active_12500_alt_12506, D, _D_prev_12499, __D_new_new_12501_alt_12519, __D_new_new_12501_in_dense_12521, __active_12500_in_dense_12508, _D_new_new_12501, _G_stored_12527, _G_stored_12536, _active_12500, G, _changed_12502, finch_size(__active_12500_alt_12506, 0))
        end
    end
    _changed_12502 = glam_release!(_changed_12502, glam_args)
    __active_12500_in_alt_12518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12501_in_dense_12521, __active_12500_in_alt_12518, D, ) = kernel_47018474b480470796f243ae82da8b0e(__active_12500_in_dense_12508, __D_new_new_12501_in_dense_12521, D, __active_12500_in_alt_12518)
    __D_new_new_12501_alt_12519 = glam_release!(__D_new_new_12501_alt_12519, glam_args)
    __D_new_new_12501_nnz_count_12522 = glam_release!(__D_new_new_12501_nnz_count_12522, glam_args)
    __active_12500_alt_12506 = glam_release!(__active_12500_alt_12506, glam_args)
    __active_12500_in_dense_12508 = glam_release!(__active_12500_in_dense_12508, glam_args)
    __active_12500_nnz_count_12509 = glam_release!(__active_12500_nnz_count_12509, glam_args)
    _D_new_new_12501 = glam_release!(_D_new_new_12501, glam_args)
    _D_prev_12499 = glam_release!(_D_prev_12499, glam_args)
    _G_stored_12527 = glam_release!(_G_stored_12527, glam_args)
    _G_stored_12536 = glam_release!(_G_stored_12536, glam_args)
    _active_12500 = glam_release!(_active_12500, glam_args)
    if __active_12500_in_alt_12518[]
        __active_12500_in_alt_12518 = glam_release!(__active_12500_in_alt_12518, glam_args)
    else
        __active_12500_in_alt_12518 = glam_release!(__active_12500_in_alt_12518, glam_args)
    end
    __D_new_new_12501_in_alt_12541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12501_in_alt_12541, D, ) = kernel_d7773d2bf98747289eb64dad3008eb81(__D_new_new_12501_in_dense_12521, D, __D_new_new_12501_in_alt_12541)
    __D_new_new_12501_in_dense_12521 = glam_release!(__D_new_new_12501_in_dense_12521, glam_args)
    if __D_new_new_12501_in_alt_12541[]
        __D_new_new_12501_in_alt_12541 = glam_release!(__D_new_new_12501_in_alt_12541, glam_args)
    else
        __D_new_new_12501_in_alt_12541 = glam_release!(__D_new_new_12501_in_alt_12541, glam_args)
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
