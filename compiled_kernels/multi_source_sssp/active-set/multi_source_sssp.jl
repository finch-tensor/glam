module Glam_multi_source_sssp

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#17641 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17642 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#17641, #init_arg#17642, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9e3232848bbc408991786edee3b2867a_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_9e3232848bbc408991786edee3b2867a(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9e3232848bbc408991786edee3b2867a_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#17649 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17650 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17644_nnz_count#17655 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#17643, #active#17644, #init_arg#17649, #init_arg#17650, D, G, ##active#17644_nnz_count#17655
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_1c2a6a78ad4446d9ac47fc37e240d9cb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= Inf
        for v21 = 1:v9
            for v22 = 1:v10
                v3[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(v0[v22,v21],0.0,Inf)
            end
        end
        v4 .= Inf
        v8 .= 0
        v5 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v3[v24,v23]
                    v4[v24,v23] <<Finch.initwrite(Inf)>>= v25
                    v8[] += !isequal(v25,Inf)
                    v5[v24,v23] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        v6[] := finch_size(v1,0)
        v7[] := finch_size(v1,1)
        return v5,v4,v6,v7,v3,v2,v8
    end
end)

function kernel_1c2a6a78ad4446d9ac47fc37e240d9cb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_1c2a6a78ad4446d9ac47fc37e240d9cb_scalars(v0, v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x, glam_results)
end

# block kernel 2
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17646 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#17652 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17653 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#17645, #D_prev#17643, #active#17644, #changed#17646, #init_arg#17652, #init_arg#17653, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_05ebf63f9684421fa3ddefde6159dc29_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := true
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v0,1)
        return v1,v2,v0,v5,v6,v7,v3,v4
    end
end)

function kernel_05ebf63f9684421fa3ddefde6159dc29(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_05ebf63f9684421fa3ddefde6159dc29_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 3
# arguments: #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17646 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#17667 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17668 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#17644_alt#17651, ##active#17644_in_dense#17654, #D_new_new#17645, #D_prev#17643, #active#17644, #changed#17646, #init_arg#17667, #init_arg#17668, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d95ff51accd5406dadcf186093459c85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := true
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v7,v0,v2,v3,v4,v8,v9,v5,v6
    end
end)

function kernel_d95ff51accd5406dadcf186093459c85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_d95ff51accd5406dadcf186093459c85_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 4
# arguments: ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17646 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_in_dense#17654, #D_new_new#17645, #D_prev#17643, #active#17644, #changed#17646, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b4de3f44b8c24229b0ba2f051f3e49ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_b4de3f44b8c24229b0ba2f051f3e49ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_b4de3f44b8c24229b0ba2f051f3e49ad_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: ##active#17644_stored#17672 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17644_stored#17673 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_est#17675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_use_dense#17671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17671, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8e63b393551443d7bb83391a39db8884_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v12,v6,v4,v7,v3,v8,v9,v10,v2
    end
end)

function kernel_8e63b393551443d7bb83391a39db8884(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_8e63b393551443d7bb83391a39db8884_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_nnz_count#17670 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17645_alt#17666, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G, ##D_new_new#17645_nnz_count#17670
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_983647fac5124e0d9982aaa187eddfd7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_983647fac5124e0d9982aaa187eddfd7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_983647fac5124e0d9982aaa187eddfd7_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 7
# arguments: ##D_new_new#17645_stored#17676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_to_sparse#17678 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_to_sparse#17678, ##D_new_new#17645_use_dense#17671, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ddce00764771428c879ea0bd6fae4a92_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v12,v11,v4,v2,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_ddce00764771428c879ea0bd6fae4a92(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ddce00764771428c879ea0bd6fae4a92_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17671, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cfc68a4b1fdd4b5c9a3542d1b531484c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        v9[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    end
                end
            end
        end
        return v9,v1,v2,v0,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17671, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ff4a5a63f2a24bbd826e586c12a9182d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v3,v4,v5,v6,v7,v0,v8,v1
    end
end)

function kernel_ff4a5a63f2a24bbd826e586c12a9182d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_ff4a5a63f2a24bbd826e586c12a9182d_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ##D_new_new#17645_use_dense#17671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_773c82f5cf264bc4ba998867056dc0fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_773c82f5cf264bc4ba998867056dc0fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_773c82f5cf264bc4ba998867056dc0fc_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#17644_alt#17651_stored#17680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_est#17682 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_use_dense#17679 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17679, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7f62267e304842cca1b4df90657a79f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v11,v0,v4,v6,v7,v3,v8,v9,v2
    end
end)

function kernel_7f62267e304842cca1b4df90657a79f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7f62267e304842cca1b4df90657a79f2_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 12
# arguments: ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_nnz_count#17670 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17645_alt#17666, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G, ##D_new_new#17645_nnz_count#17670
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_77008f9fa9b145ed9996776b5d78bd2f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_77008f9fa9b145ed9996776b5d78bd2f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_77008f9fa9b145ed9996776b5d78bd2f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 13
# arguments: ##D_new_new#17645_stored#17683 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17679 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_to_sparse#17685 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_to_sparse#17685, ##D_new_new#17645_use_dense#17679, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_ddce00764771428c879ea0bd6fae4a92

# block kernel 14
# arguments: #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17679 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17679, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_cfc68a4b1fdd4b5c9a3542d1b531484c

# block kernel 15
# arguments: ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_use_dense#17679 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_use_dense#17679, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f01ac1e2223449ef928e0297de5267c2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v9 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            let v28 = v1[v27,v25]
                                if !isequal((v26 + v28),Inf)
                                    v9[v27,v24] <<min>>= (v26 + v28)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v9,v2,v0,v3,v4,v5,v6,v7,v8,v1
    end
end)

function kernel_f01ac1e2223449ef928e0297de5267c2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_f01ac1e2223449ef928e0297de5267c2_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: ##D_new_new#17645_use_dense#17679 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_773c82f5cf264bc4ba998867056dc0fc

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_4937a05ba3214b67a3888a9b50d7d294_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_4937a05ba3214b67a3888a9b50d7d294(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_4937a05ba3214b67a3888a9b50d7d294_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: #D_stored#17657 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_est#17661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_01de7fe6dfeb4ee2babaf799051ee52d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min((v0[] * v1[]),(v2[] * v3[])),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v15,v8,v9,v10,v11,v4,v12,v13
    end
end)

function kernel_01de7fe6dfeb4ee2babaf799051ee52d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_01de7fe6dfeb4ee2babaf799051ee52d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_nnz_count#17655 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G, ##active#17644_nnz_count#17655
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e5846de359de45d68261b6812536d79d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_e5846de359de45d68261b6812536d79d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_e5846de359de45d68261b6812536d79d_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 20
# arguments: ##active#17644_stored#17662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17644_stored#17663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_to_sparse#17664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_to_sparse#17664, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_566fba6f2f1e4c39ada56fd794d3916c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_566fba6f2f1e4c39ada56fd794d3916c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_566fba6f2f1e4c39ada56fd794d3916c_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e41271da09b04a009093618636e9b96f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        v10[v26,v25] <<Finch.initwrite(Inf)>>= v27
                    end
                end
            end
        end
        return v1,v2,v10,v3,v4,v5,v6,v7,v0,v8,v9
    end
end)

function kernel_e41271da09b04a009093618636e9b96f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e41271da09b04a009093618636e9b96f_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_0b2c6e07a06b43c39b03f46fe1def3d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v10,v5,v0,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_0b2c6e07a06b43c39b03f46fe1def3d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_0b2c6e07a06b43c39b03f46fe1def3d3_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_e9a82d73dea14c65986f95be596d7261_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e9a82d73dea14c65986f95be596d7261(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e9a82d73dea14c65986f95be596d7261_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 24
# arguments: #D_stored#17657 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#17645_stored#17660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_est#17661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_01de7fe6dfeb4ee2babaf799051ee52d

# block kernel 25
# arguments: ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_nnz_count#17655 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G, ##active#17644_nnz_count#17655
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ba5d0ecd2e854517946b07609fe10840_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_ba5d0ecd2e854517946b07609fe10840(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ba5d0ecd2e854517946b07609fe10840_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ##active#17644_stored#17662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17644_stored#17663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_to_sparse#17664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_to_sparse#17664, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_566fba6f2f1e4c39ada56fd794d3916c

# block kernel 27
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
# reuses kernel_e41271da09b04a009093618636e9b96f

# block kernel 28
# arguments: ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a8f11750adf14401bd26fa14887302f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                                v10[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v10,v4,v5,v1,v6,v7,v8,v2,v9
    end
end)

function kernel_a8f11750adf14401bd26fa14887302f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_a8f11750adf14401bd26fa14887302f5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 29
# arguments: ##active#17644_use_dense#17656 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_in_dense#17654, ##active#17644_use_dense#17656, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_69d9e05049b345d0aa182baf656374a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_69d9e05049b345d0aa182baf656374a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_69d9e05049b345d0aa182baf656374a8_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_in_dense#17654, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, #changed#17646, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_60d664108efd432485c5f1f6eb092dbd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_60d664108efd432485c5f1f6eb092dbd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_60d664108efd432485c5f1f6eb092dbd_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 31
# arguments: ##active#17644_alt#17651 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17643 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_alt#17666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#17645 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#17674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#17681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#17644 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17646 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_alt#17666, ##D_new_new#17645_in_dense#17669, ##active#17644_alt#17651, ##active#17644_in_dense#17654, #D_new_new#17645, #D_prev#17643, #G_stored#17674, #G_stored#17681, #active#17644, #changed#17646, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4ccb022b0b6f49c7928cd93eae302839_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_4ccb022b0b6f49c7928cd93eae302839(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4ccb022b0b6f49c7928cd93eae302839_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 32
# arguments: ##active#17644_in_dense#17654 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17644_in_alt#17665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_in_dense#17669, ##active#17644_in_alt#17665, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e70d128c96a24ee8bb9574ba3b388027_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_e70d128c96a24ee8bb9574ba3b388027(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_e70d128c96a24ee8bb9574ba3b388027_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: ##D_new_new#17645_in_dense#17669 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#17645_in_alt#17686 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#17645_in_alt#17686, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ab4f6986d5ef4ab3aafb460db7d37784_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_ab4f6986d5ef4ab3aafb460db7d37784(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_ab4f6986d5ef4ab3aafb460db7d37784_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local _init_arg_17641, _init_arg_17642, D_new, D, _active_17644, _D_prev_17643, _init_arg_17649, _init_arg_17650, __active_17644_nnz_count_17655, _D_new_new_17645, __D_new_new_17645_nnz_count_17670, _changed_17646, _init_arg_17652, _init_arg_17653, __active_17644_alt_17651, __active_17644_in_dense_17654, _init_arg_17667, _init_arg_17668, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, _G_stored_17674, _G_stored_17681, __active_17644_stored_17672, __active_17644_stored_17673, __D_new_new_17645_est_17675, __D_new_new_17645_use_dense_17671, __D_new_new_17645_stored_17676, __D_new_new_17645_stored_17677, __D_new_new_17645_to_sparse_17678, ___active_17644_alt_17651_stored_17680, __D_new_new_17645_est_17682, __D_new_new_17645_use_dense_17679, __D_new_new_17645_stored_17683, __D_new_new_17645_stored_17684, __D_new_new_17645_to_sparse_17685, _D_stored_17657, _D_stored_17658, __D_new_new_17645_stored_17659, __D_new_new_17645_stored_17660, __active_17644_est_17661, __active_17644_use_dense_17656, __active_17644_stored_17662, __active_17644_stored_17663, __active_17644_to_sparse_17664, __active_17644_in_alt_17665, __D_new_new_17645_in_alt_17686
    glam_args = (G, S, )
    _init_arg_17641 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_17642 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_17641, _init_arg_17642, G, S, ) = kernel_9e3232848bbc408991786edee3b2867a(S, G, _init_arg_17641, _init_arg_17642)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17641[]) * Int(_init_arg_17642[]))), Int(_init_arg_17642[])), Int(_init_arg_17641[])))
    _init_arg_17641 = glam_release!(_init_arg_17641, glam_args)
    _init_arg_17642 = glam_release!(_init_arg_17642, glam_args)
    D = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _active_17644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_17643 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _init_arg_17649 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_17650 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __active_17644_nnz_count_17655 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_prev_17643, _active_17644, _init_arg_17649, _init_arg_17650, D, G, __active_17644_nnz_count_17655, ) = kernel_1c2a6a78ad4446d9ac47fc37e240d9cb(S, D_new, G, D, _active_17644, _D_prev_17643, _init_arg_17649, _init_arg_17650, __active_17644_nnz_count_17655, finch_size(S, 0), finch_size(S, 1))
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_17645 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17649[]) * Int(_init_arg_17650[]))), Int(_init_arg_17650[])), Int(_init_arg_17649[])))
    _init_arg_17649 = glam_release!(_init_arg_17649, glam_args)
    _init_arg_17650 = glam_release!(_init_arg_17650, glam_args)
    __D_new_new_17645_nnz_count_17670 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_17646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_17652 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_17653 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_new_new_17645, _D_prev_17643, _active_17644, _changed_17646, _init_arg_17652, _init_arg_17653, D, G, ) = kernel_05ebf63f9684421fa3ddefde6159dc29(_active_17644, _D_new_new_17645, _D_prev_17643, D, G, _changed_17646, _init_arg_17652, _init_arg_17653)
    __active_17644_alt_17651 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17652[]) * Int(_init_arg_17653[]))), Int(_init_arg_17653[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17652[]) + 1)), zeros(Bool, Int(_init_arg_17652[]) * Int(_init_arg_17653[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17652[])))
    _init_arg_17652 = glam_release!(_init_arg_17652, glam_args)
    _init_arg_17653 = glam_release!(_init_arg_17653, glam_args)
    __active_17644_in_dense_17654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_17667 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_17668 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _D_prev_17643, _active_17644, _changed_17646, _init_arg_17667, _init_arg_17668, D, G, ) = kernel_d95ff51accd5406dadcf186093459c85(_D_new_new_17645, __active_17644_alt_17651, _D_prev_17643, _active_17644, _changed_17646, D, G, __active_17644_in_dense_17654, _init_arg_17667, _init_arg_17668)
    __D_new_new_17645_alt_17666 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17667[]) * Int(_init_arg_17668[]))), Int(_init_arg_17668[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17667[]) + 1)), zeros(Bool, Int(_init_arg_17667[]) * Int(_init_arg_17668[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17667[])))
    _init_arg_17667 = glam_release!(_init_arg_17667, glam_args)
    _init_arg_17668 = glam_release!(_init_arg_17668, glam_args)
    __D_new_new_17645_in_dense_17669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _D_prev_17643, _active_17644, _changed_17646, D, G, ) = kernel_b4de3f44b8c24229b0ba2f051f3e49ad(__D_new_new_17645_alt_17666, __active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _D_prev_17643, _active_17644, _changed_17646, D, G, __D_new_new_17645_in_dense_17669)
    _G_stored_17674 = glam_dimension_size(G, 1)
    _G_stored_17681 = glam_dimension_size(G, 1)
    while _changed_17646[]
        _changed_17646 = glam_release!(_changed_17646, glam_args)
        __D_new_new_17645_in_dense_17669 = glam_release!(__D_new_new_17645_in_dense_17669, glam_args)
        if __active_17644_in_dense_17654[]
            __active_17644_in_dense_17654 = glam_release!(__active_17644_in_dense_17654, glam_args)
            __active_17644_stored_17672 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 0)
            __active_17644_stored_17673 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 1)
            __D_new_new_17645_est_17675 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17645_use_dense_17671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_8e63b393551443d7bb83391a39db8884(__active_17644_stored_17672, __active_17644_stored_17673, G, _G_stored_17674, _D_new_new_17645, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_prev_17643, _G_stored_17681, _active_17644, D, __D_new_new_17645_est_17675, __D_new_new_17645_use_dense_17671)
            __D_new_new_17645_est_17675 = glam_release!(__D_new_new_17645_est_17675, glam_args)
            __active_17644_stored_17672 = glam_release!(__active_17644_stored_17672, glam_args)
            __active_17644_stored_17673 = glam_release!(__active_17644_stored_17673, glam_args)
            if __D_new_new_17645_use_dense_17671[]
                __D_new_new_17645_nnz_count_17670 = glam_release!(__D_new_new_17645_nnz_count_17670, glam_args)
                _D_new_new_17645 = glam_release!(_D_new_new_17645, glam_args)
                _D_new_new_17645 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_17644, 0), finch_size(G, 1), ))
                __D_new_new_17645_nnz_count_17670 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_nnz_count_17670, ) = kernel_983647fac5124e0d9982aaa187eddfd7(_active_17644, G, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, _D_new_new_17645, __D_new_new_17645_nnz_count_17670, finch_size(_active_17644, 0), finch_size(_active_17644, 1), finch_size(G, 1))
                __D_new_new_17645_use_dense_17671 = glam_release!(__D_new_new_17645_use_dense_17671, glam_args)
                __D_new_new_17645_stored_17676 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 0)
                __D_new_new_17645_stored_17677 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 1)
                __D_new_new_17645_use_dense_17671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17645_to_sparse_17678 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_to_sparse_17678, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_ddce00764771428c879ea0bd6fae4a92(__D_new_new_17645_stored_17676, __D_new_new_17645_stored_17677, _D_new_new_17645, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_use_dense_17671, __D_new_new_17645_to_sparse_17678)
                __D_new_new_17645_stored_17676 = glam_release!(__D_new_new_17645_stored_17676, glam_args)
                __D_new_new_17645_stored_17677 = glam_release!(__D_new_new_17645_stored_17677, glam_args)
                if __D_new_new_17645_to_sparse_17678[]
                    __D_new_new_17645_to_sparse_17678 = glam_release!(__D_new_new_17645_to_sparse_17678, glam_args)
                    __D_new_new_17645_alt_17666 = glam_release!(__D_new_new_17645_alt_17666, glam_args)
                    __D_new_new_17645_alt_17666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1), ))
                    (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(_D_new_new_17645, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_alt_17666, finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1))
                else
                    __D_new_new_17645_to_sparse_17678 = glam_release!(__D_new_new_17645_to_sparse_17678, glam_args)
                end
            else
                __D_new_new_17645_alt_17666 = glam_release!(__D_new_new_17645_alt_17666, glam_args)
                __D_new_new_17645_alt_17666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17644, 0), finch_size(G, 1), ))
                (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_ff4a5a63f2a24bbd826e586c12a9182d(_active_17644, G, __D_new_new_17645_use_dense_17671, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, __D_new_new_17645_alt_17666, finch_size(_active_17644, 0), finch_size(_active_17644, 1), finch_size(G, 1))
            end
            __D_new_new_17645_in_dense_17669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_773c82f5cf264bc4ba998867056dc0fc(__D_new_new_17645_use_dense_17671, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_in_dense_17669)
            __D_new_new_17645_use_dense_17671 = glam_release!(__D_new_new_17645_use_dense_17671, glam_args)
        else
            __active_17644_in_dense_17654 = glam_release!(__active_17644_in_dense_17654, glam_args)
            ___active_17644_alt_17651_stored_17680 = glam_dimension_size(__active_17644_alt_17651, 1)
            __D_new_new_17645_est_17682 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_17645_use_dense_17679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17679, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_7f62267e304842cca1b4df90657a79f2(__active_17644_alt_17651, ___active_17644_alt_17651_stored_17680, G, _G_stored_17681, _D_new_new_17645, __D_new_new_17645_alt_17666, _D_prev_17643, _G_stored_17674, _active_17644, D, __D_new_new_17645_est_17682, __D_new_new_17645_use_dense_17679)
            ___active_17644_alt_17651_stored_17680 = glam_release!(___active_17644_alt_17651_stored_17680, glam_args)
            __D_new_new_17645_est_17682 = glam_release!(__D_new_new_17645_est_17682, glam_args)
            if __D_new_new_17645_use_dense_17679[]
                __D_new_new_17645_nnz_count_17670 = glam_release!(__D_new_new_17645_nnz_count_17670, glam_args)
                _D_new_new_17645 = glam_release!(_D_new_new_17645, glam_args)
                _D_new_new_17645 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_17644_alt_17651, 0), finch_size(G, 1), ))
                __D_new_new_17645_nnz_count_17670 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_nnz_count_17670, ) = kernel_77008f9fa9b145ed9996776b5d78bd2f(__active_17644_alt_17651, G, __D_new_new_17645_alt_17666, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, _D_new_new_17645, __D_new_new_17645_nnz_count_17670, finch_size(__active_17644_alt_17651, 0), finch_size(__active_17644_alt_17651, 1), finch_size(G, 1))
                __D_new_new_17645_use_dense_17679 = glam_release!(__D_new_new_17645_use_dense_17679, glam_args)
                __D_new_new_17645_stored_17683 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 0)
                __D_new_new_17645_stored_17684 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 1)
                __D_new_new_17645_use_dense_17679 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_17645_to_sparse_17685 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_to_sparse_17685, __D_new_new_17645_use_dense_17679, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_ddce00764771428c879ea0bd6fae4a92(__D_new_new_17645_stored_17683, __D_new_new_17645_stored_17684, _D_new_new_17645, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_use_dense_17679, __D_new_new_17645_to_sparse_17685)
                __D_new_new_17645_stored_17683 = glam_release!(__D_new_new_17645_stored_17683, glam_args)
                __D_new_new_17645_stored_17684 = glam_release!(__D_new_new_17645_stored_17684, glam_args)
                if __D_new_new_17645_to_sparse_17685[]
                    __D_new_new_17645_to_sparse_17685 = glam_release!(__D_new_new_17645_to_sparse_17685, glam_args)
                    __D_new_new_17645_alt_17666 = glam_release!(__D_new_new_17645_alt_17666, glam_args)
                    __D_new_new_17645_alt_17666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1), ))
                    (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17679, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(_D_new_new_17645, __D_new_new_17645_use_dense_17679, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_alt_17666, finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1))
                else
                    __D_new_new_17645_to_sparse_17685 = glam_release!(__D_new_new_17645_to_sparse_17685, glam_args)
                end
            else
                __D_new_new_17645_alt_17666 = glam_release!(__D_new_new_17645_alt_17666, glam_args)
                __D_new_new_17645_alt_17666 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_17644_alt_17651, 0), finch_size(G, 1), ))
                (__D_new_new_17645_alt_17666, __D_new_new_17645_use_dense_17679, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_f01ac1e2223449ef928e0297de5267c2(__active_17644_alt_17651, G, __D_new_new_17645_use_dense_17679, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, __D_new_new_17645_alt_17666, finch_size(__active_17644_alt_17651, 0), finch_size(__active_17644_alt_17651, 1), finch_size(G, 1))
            end
            __D_new_new_17645_in_dense_17669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_773c82f5cf264bc4ba998867056dc0fc(__D_new_new_17645_use_dense_17679, __D_new_new_17645_alt_17666, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __D_new_new_17645_in_dense_17669)
            __D_new_new_17645_use_dense_17679 = glam_release!(__D_new_new_17645_use_dense_17679, glam_args)
        end
        if __D_new_new_17645_in_dense_17669[]
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_4937a05ba3214b67a3888a9b50d7d294(D, _D_new_new_17645, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, G, finch_size(D, 0), finch_size(D, 1))
            _D_stored_17657 = glam_dimension_size(D, 0)
            _D_stored_17658 = glam_dimension_size(D, 1)
            __D_new_new_17645_stored_17659 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 0)
            __D_new_new_17645_stored_17660 = glam_nnz(_D_new_new_17645, __D_new_new_17645_nnz_count_17670, 1)
            __active_17644_est_17661 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17644_use_dense_17656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_01de7fe6dfeb4ee2babaf799051ee52d(_D_stored_17657, _D_stored_17658, __D_new_new_17645_stored_17659, __D_new_new_17645_stored_17660, _active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_est_17661, __active_17644_use_dense_17656)
            __D_new_new_17645_stored_17659 = glam_release!(__D_new_new_17645_stored_17659, glam_args)
            __D_new_new_17645_stored_17660 = glam_release!(__D_new_new_17645_stored_17660, glam_args)
            __active_17644_est_17661 = glam_release!(__active_17644_est_17661, glam_args)
            _D_stored_17657 = glam_release!(_D_stored_17657, glam_args)
            _D_stored_17658 = glam_release!(_D_stored_17658, glam_args)
            if __active_17644_use_dense_17656[]
                __active_17644_nnz_count_17655 = glam_release!(__active_17644_nnz_count_17655, glam_args)
                _active_17644 = glam_release!(_active_17644, glam_args)
                _active_17644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1), ))
                __active_17644_nnz_count_17655 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __active_17644_nnz_count_17655, ) = kernel_e5846de359de45d68261b6812536d79d(_D_new_new_17645, _D_prev_17643, D, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _G_stored_17674, _G_stored_17681, G, _active_17644, __active_17644_nnz_count_17655, finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1))
                __active_17644_use_dense_17656 = glam_release!(__active_17644_use_dense_17656, glam_args)
                __active_17644_stored_17662 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 0)
                __active_17644_stored_17663 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 1)
                __active_17644_use_dense_17656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17644_to_sparse_17664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_to_sparse_17664, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_566fba6f2f1e4c39ada56fd794d3916c(__active_17644_stored_17662, __active_17644_stored_17663, _active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_use_dense_17656, __active_17644_to_sparse_17664)
                __active_17644_stored_17662 = glam_release!(__active_17644_stored_17662, glam_args)
                __active_17644_stored_17663 = glam_release!(__active_17644_stored_17663, glam_args)
                if __active_17644_to_sparse_17664[]
                    __active_17644_to_sparse_17664 = glam_release!(__active_17644_to_sparse_17664, glam_args)
                    __active_17644_alt_17651 = glam_release!(__active_17644_alt_17651, glam_args)
                    __active_17644_alt_17651 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17644, 0), finch_size(_active_17644, 1), ))
                    (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_e41271da09b04a009093618636e9b96f(_active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_alt_17651, finch_size(_active_17644, 0), finch_size(_active_17644, 1))
                else
                    __active_17644_to_sparse_17664 = glam_release!(__active_17644_to_sparse_17664, glam_args)
                end
            else
                __active_17644_alt_17651 = glam_release!(__active_17644_alt_17651, glam_args)
                __active_17644_alt_17651 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1), ))
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_0b2c6e07a06b43c39b03f46fe1def3d3(_D_new_new_17645, _D_prev_17643, D, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_use_dense_17656, _G_stored_17674, _G_stored_17681, _active_17644, G, __active_17644_alt_17651, finch_size(_D_new_new_17645, 0), finch_size(_D_new_new_17645, 1))
            end
        else
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_e9a82d73dea14c65986f95be596d7261(D, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, G, finch_size(D, 0), finch_size(D, 1))
            _D_stored_17657 = glam_dimension_size(D, 0)
            _D_stored_17658 = glam_dimension_size(D, 1)
            __D_new_new_17645_stored_17659 = glam_dimension_size(__D_new_new_17645_alt_17666, 0)
            __D_new_new_17645_stored_17660 = glam_dimension_size(__D_new_new_17645_alt_17666, 1)
            __active_17644_est_17661 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_17644_use_dense_17656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_01de7fe6dfeb4ee2babaf799051ee52d(_D_stored_17657, _D_stored_17658, __D_new_new_17645_stored_17659, __D_new_new_17645_stored_17660, _active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_est_17661, __active_17644_use_dense_17656)
            __D_new_new_17645_stored_17659 = glam_release!(__D_new_new_17645_stored_17659, glam_args)
            __D_new_new_17645_stored_17660 = glam_release!(__D_new_new_17645_stored_17660, glam_args)
            __active_17644_est_17661 = glam_release!(__active_17644_est_17661, glam_args)
            _D_stored_17657 = glam_release!(_D_stored_17657, glam_args)
            _D_stored_17658 = glam_release!(_D_stored_17658, glam_args)
            if __active_17644_use_dense_17656[]
                __active_17644_nnz_count_17655 = glam_release!(__active_17644_nnz_count_17655, glam_args)
                _active_17644 = glam_release!(_active_17644, glam_args)
                _active_17644 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_17645_alt_17666, 0), finch_size(__D_new_new_17645_alt_17666, 1), ))
                __active_17644_nnz_count_17655 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __active_17644_nnz_count_17655, ) = kernel_ba5d0ecd2e854517946b07609fe10840(__D_new_new_17645_alt_17666, _D_prev_17643, D, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _G_stored_17674, _G_stored_17681, G, _active_17644, __active_17644_nnz_count_17655, finch_size(__D_new_new_17645_alt_17666, 0), finch_size(__D_new_new_17645_alt_17666, 1))
                __active_17644_use_dense_17656 = glam_release!(__active_17644_use_dense_17656, glam_args)
                __active_17644_stored_17662 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 0)
                __active_17644_stored_17663 = glam_nnz(_active_17644, __active_17644_nnz_count_17655, 1)
                __active_17644_use_dense_17656 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_17644_to_sparse_17664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_to_sparse_17664, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_566fba6f2f1e4c39ada56fd794d3916c(__active_17644_stored_17662, __active_17644_stored_17663, _active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_use_dense_17656, __active_17644_to_sparse_17664)
                __active_17644_stored_17662 = glam_release!(__active_17644_stored_17662, glam_args)
                __active_17644_stored_17663 = glam_release!(__active_17644_stored_17663, glam_args)
                if __active_17644_to_sparse_17664[]
                    __active_17644_to_sparse_17664 = glam_release!(__active_17644_to_sparse_17664, glam_args)
                    __active_17644_alt_17651 = glam_release!(__active_17644_alt_17651, glam_args)
                    __active_17644_alt_17651 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_17644, 0), finch_size(_active_17644, 1), ))
                    (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_e41271da09b04a009093618636e9b96f(_active_17644, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, D, G, __active_17644_alt_17651, finch_size(_active_17644, 0), finch_size(_active_17644, 1))
                else
                    __active_17644_to_sparse_17664 = glam_release!(__active_17644_to_sparse_17664, glam_args)
                end
            else
                __active_17644_alt_17651 = glam_release!(__active_17644_alt_17651, glam_args)
                __active_17644_alt_17651 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_17645_alt_17666, 0), finch_size(__D_new_new_17645_alt_17666, 1), ))
                (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_a8f11750adf14401bd26fa14887302f5(__D_new_new_17645_alt_17666, _D_prev_17643, D, __D_new_new_17645_in_dense_17669, __active_17644_use_dense_17656, _D_new_new_17645, _G_stored_17674, _G_stored_17681, _active_17644, G, __active_17644_alt_17651, finch_size(__D_new_new_17645_alt_17666, 0), finch_size(__D_new_new_17645_alt_17666, 1))
            end
        end
        __active_17644_in_dense_17654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_in_dense_17654, __active_17644_use_dense_17656, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, ) = kernel_69d9e05049b345d0aa182baf656374a8(__active_17644_use_dense_17656, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, D, G, __active_17644_in_dense_17654)
        if __active_17644_use_dense_17656[]
            __active_17644_use_dense_17656 = glam_release!(__active_17644_use_dense_17656, glam_args)
            _changed_17646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, _changed_17646, D, G, ) = kernel_60d664108efd432485c5f1f6eb092dbd(_active_17644, D, _D_prev_17643, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _G_stored_17674, _G_stored_17681, G, _changed_17646, finch_size(_active_17644, 0), finch_size(_active_17644, 1))
        else
            __active_17644_use_dense_17656 = glam_release!(__active_17644_use_dense_17656, glam_args)
            _changed_17646 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_alt_17651, __active_17644_in_dense_17654, _D_new_new_17645, _D_prev_17643, _G_stored_17674, _G_stored_17681, _active_17644, _changed_17646, D, G, ) = kernel_4ccb022b0b6f49c7928cd93eae302839(__active_17644_alt_17651, D, _D_prev_17643, __D_new_new_17645_alt_17666, __D_new_new_17645_in_dense_17669, __active_17644_in_dense_17654, _D_new_new_17645, _G_stored_17674, _G_stored_17681, _active_17644, G, _changed_17646, finch_size(__active_17644_alt_17651, 0), finch_size(__active_17644_alt_17651, 1))
        end
    end
    _changed_17646 = glam_release!(_changed_17646, glam_args)
    __active_17644_in_alt_17665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17645_in_dense_17669, __active_17644_in_alt_17665, D, ) = kernel_e70d128c96a24ee8bb9574ba3b388027(__active_17644_in_dense_17654, __D_new_new_17645_in_dense_17669, D, __active_17644_in_alt_17665)
    __D_new_new_17645_alt_17666 = glam_release!(__D_new_new_17645_alt_17666, glam_args)
    __D_new_new_17645_nnz_count_17670 = glam_release!(__D_new_new_17645_nnz_count_17670, glam_args)
    __active_17644_alt_17651 = glam_release!(__active_17644_alt_17651, glam_args)
    __active_17644_in_dense_17654 = glam_release!(__active_17644_in_dense_17654, glam_args)
    __active_17644_nnz_count_17655 = glam_release!(__active_17644_nnz_count_17655, glam_args)
    _D_new_new_17645 = glam_release!(_D_new_new_17645, glam_args)
    _D_prev_17643 = glam_release!(_D_prev_17643, glam_args)
    _G_stored_17674 = glam_release!(_G_stored_17674, glam_args)
    _G_stored_17681 = glam_release!(_G_stored_17681, glam_args)
    _active_17644 = glam_release!(_active_17644, glam_args)
    if __active_17644_in_alt_17665[]
        __active_17644_in_alt_17665 = glam_release!(__active_17644_in_alt_17665, glam_args)
    else
        __active_17644_in_alt_17665 = glam_release!(__active_17644_in_alt_17665, glam_args)
    end
    __D_new_new_17645_in_alt_17686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_17645_in_alt_17686, D, ) = kernel_ab4f6986d5ef4ab3aafb460db7d37784(__D_new_new_17645_in_dense_17669, D, __D_new_new_17645_in_alt_17686)
    __D_new_new_17645_in_dense_17669 = glam_release!(__D_new_new_17645_in_dense_17669, glam_args)
    if __D_new_new_17645_in_alt_17686[]
        __D_new_new_17645_in_alt_17686 = glam_release!(__D_new_new_17645_in_alt_17686, glam_args)
    else
        __D_new_new_17645_in_alt_17686 = glam_release!(__D_new_new_17645_in_alt_17686, glam_args)
    end
    return (D, )
end

function glam_call(sources, perms, targets, args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    glam_register_transposes!(sources, perms, targets)
    results = multi_source_sssp(args...)
    empty!(GLAM_TRANSPOSES)
    empty!(GLAM_PROVIDED)
    return results
end

end
