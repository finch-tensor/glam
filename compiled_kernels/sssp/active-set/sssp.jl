module Glam_sssp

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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12650_nnz_count#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#12650_nnz_count#12659_local#12714 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#12649, #active#12650, D, D_new, G, ##active#12650_nnz_count#12659
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_8d6c22f5beaf454794af4d65fb230a6b(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v4 .= Inf
        v7 .= 0
        v5 .= Inf
        for v14 = 1:v8
            let v15 = v0[v14]
                v4[v14] <<Finch.initwrite(Inf)>>= v15
                v7[] += !isequal(v15,Inf)
                v5[v14] <<Finch.initwrite(Inf)>>= v15
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v5,v4,v0,v2,v3,v6
    end
end)

# block kernel 1
# arguments: #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#12651, #D_prev#12649, #active#12650, #changed#12652, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_04d81638bdf544af9e4c010da5025dc1(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12652 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#12650_alt#12656, ##active#12650_in_dense#12658, #D_new_new#12651, #D_prev#12649, #active#12650, #changed#12652, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d797cf6efab446cbbd322def5f5e400f(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 3
# arguments: ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#12652 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_in_dense#12658, #D_new_new#12651, #D_prev#12649, #active#12650, #changed#12652, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1b4047a731764c1dbab7d5facca52c57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 4
# arguments: ##active#12650_stored#12675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12676 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_size#12674 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_est#12678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_use_dense#12673 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12673, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d31b6fa9d67e4030bac9740dc641c98c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

# block kernel 5
# arguments: #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_nnz_count#12672 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#12651_nnz_count#12672_local#12862 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#12651_alt#12669, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G, ##D_new_new#12651_nnz_count#12672
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6e3363be49f74b619cce7eea87b941fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v13
                        v8[v21] <<min>>= (v20 + v1[v21,v19])
                    end
                end
            end
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v8[v22],Inf)
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

# block kernel 6
# arguments: ##D_new_new#12651_stored#12679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_size#12680 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_use_dense#12673 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_to_sparse#12681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_to_sparse#12681, ##D_new_new#12651_use_dense#12673, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_60ef4c4b6e9f4eb3a2202f4250f40957(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 7
# arguments: #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_use_dense#12673 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12673, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_47fbca5259f94fa3b0dc23db69e663a8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 8
# arguments: #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_use_dense#12673 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12673, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_78c96383eb434ecdac52d97cb8aacb21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 9
# arguments: ##D_new_new#12651_use_dense#12673 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_96da373828a4499db4361c4ec5da5186(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: ###active#12650_alt#12656_stored#12684 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#12685 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_size#12683 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_est#12687 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_use_dense#12682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12682, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_783fbfb2b762471e98cb837d92466237(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_nnz_count#12672 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#12651_nnz_count#12672_local#13055 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#12651_alt#12669, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G, ##D_new_new#12651_nnz_count#12672
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5d1c655514884ee2a9defae3bf818883(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v19 = 1:v11
            let v20 = v0[v19]
                if !isequal(v20,Inf)
                    for v21 = 1:v13
                        v8[v21] <<min>>= (v20 + v1[v21,v19])
                    end
                end
            end
        end
        v10 .= 0
        for v22 = 1:v13
            v10[] += !isequal(v8[v22],Inf)
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

# block kernel 12
# arguments: ##D_new_new#12651_stored#12688 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_size#12689 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_use_dense#12682 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_to_sparse#12690 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_to_sparse#12690, ##D_new_new#12651_use_dense#12682, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_60ef4c4b6e9f4eb3a2202f4250f40957

# block kernel 13
# arguments: #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_use_dense#12682 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12682, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_47fbca5259f94fa3b0dc23db69e663a8

# block kernel 14
# arguments: ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_use_dense#12682 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_use_dense#12682, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_af6e2c5e255448f2bf5ba4499ef362f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 15
# arguments: ##D_new_new#12651_use_dense#12682 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_96da373828a4499db4361c4ec5da5186

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_3024795f8b2d40a2a1c7e3368ddf80b5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 17
# arguments: #D_stored#12662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_stored#12663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_size#12661 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_est#12664 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b4fe31c091004a52a21f71eb8e357697(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 18
# arguments: #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12650_nnz_count#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#12650_nnz_count#12659_local#13340 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G, ##active#12650_nnz_count#12659
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d7de9ba5d5264122b948bdcb1de47331(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v20 = 1:v12
            let v21 = v2[v20]
                let v22 = v1[v20]
                    let v23 = v0[v20]
                        v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf)
                        v11[] += !isequal(ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf),Inf)
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 19
# arguments: ##active#12650_stored#12665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_size#12666 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_to_sparse#12667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_to_sparse#12667, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_265d300d09364b5db07310cd37976b05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 20
# arguments: #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_91b7808709564fd8af8715c36a8bda30(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 21
# arguments: #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_221be81bd1f84980988a546ef7d98002(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_35cb1cfaec854da48c9f2286ba196d61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 23
# arguments: #D_stored#12662 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#12651_stored#12663 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_size#12661 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_est#12664 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_b4fe31c091004a52a21f71eb8e357697

# block kernel 24
# arguments: ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12650_nnz_count#12659 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#12650_nnz_count#12659_local#13510 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G, ##active#12650_nnz_count#12659
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_d6fe5c7c25454fb7bbd0d84bcf9e19c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v20 = 1:v12
            let v21 = v2[v20]
                let v22 = v1[v20]
                    let v23 = v0[v20]
                        v9[v20] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf)
                        v11[] += !isequal(ifelse(Finch.and(!isequal(v23,Inf),!isequal(v22,v21)),v21,Inf),Inf)
                    end
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

# block kernel 25
# arguments: ##active#12650_stored#12665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#12650_size#12666 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_to_sparse#12667 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_to_sparse#12667, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_265d300d09364b5db07310cd37976b05

# block kernel 26
# arguments: #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
# reuses kernel_91b7808709564fd8af8715c36a8bda30

# block kernel 27
# arguments: ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_e51faee7fde94dac9f7dbfc6ca1f2ecf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 28
# arguments: ##active#12650_use_dense#12660 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_in_dense#12658, ##active#12650_use_dense#12660, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_edaa2fd1a70b42008358ada244067e3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 29
# arguments: #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12652_local#13645 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_in_dense#12658, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, #changed#12652, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
    Finch.@finch_kernel function kernel_7ed7c9d798d8499189b0804c29548779(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    v2[v21] := v1[v21]
                end
                v12[] |= !isequal(v22,Inf)
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

# block kernel 30
# arguments: ##active#12650_alt#12656 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#12649 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_alt#12669 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#12651 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#12677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#12686 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#12650 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#12652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#12652_local#13682 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#12651_alt#12669, ##D_new_new#12651_in_dense#12671, ##active#12650_alt#12656, ##active#12650_in_dense#12658, #D_new_new#12651, #D_prev#12649, #G_stored#12677, #G_stored#12686, #active#12650, #changed#12652, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
    Finch.@finch_kernel function kernel_62131f7fe2d643218089066bbe6359aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    v2[v21] := v1[v21]
                end
                v12[] |= !isequal(v22,Inf)
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

# block kernel 31
# arguments: ##active#12650_in_dense#12658 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#12650_in_alt#12668 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_in_dense#12671, ##active#12650_in_alt#12668, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b288d895e0054e67afef326d3ea84a45(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 32
# arguments: ##D_new_new#12651_in_dense#12671 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#12651_in_alt#12691 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#12651_in_alt#12691, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cb988eb0b90475cb11e864d6b615c55(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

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
    local nG0, D, D_new, _active_12650, _D_prev_12649, __active_12650_nnz_count_12659, ___active_12650_nnz_count_12659_local_12714, _init_arg_12655, _D_new_new_12651, __D_new_new_12651_nnz_count_12672, _changed_12652, _init_arg_12657, __active_12650_alt_12656, __active_12650_in_dense_12658, _init_arg_12670, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, _G_stored_12677, _G_stored_12686, __D_new_new_12651_size_12674, __active_12650_stored_12675, _G_size_12676, __D_new_new_12651_est_12678, __D_new_new_12651_use_dense_12673, ___D_new_new_12651_nnz_count_12672_local_12862, __D_new_new_12651_stored_12679, __D_new_new_12651_size_12680, __D_new_new_12651_to_sparse_12681, __D_new_new_12651_size_12683, ___active_12650_alt_12656_stored_12684, _G_size_12685, __D_new_new_12651_est_12687, __D_new_new_12651_use_dense_12682, ___D_new_new_12651_nnz_count_12672_local_13055, __D_new_new_12651_stored_12688, __D_new_new_12651_size_12689, __D_new_new_12651_to_sparse_12690, __active_12650_size_12661, _D_stored_12662, __D_new_new_12651_stored_12663, __active_12650_est_12664, __active_12650_use_dense_12660, ___active_12650_nnz_count_12659_local_13340, __active_12650_stored_12665, __active_12650_size_12666, __active_12650_to_sparse_12667, ___active_12650_nnz_count_12659_local_13510, __changed_12652_local_13645, __changed_12652_local_13682, __active_12650_in_alt_12668, __D_new_new_12651_in_alt_12691
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _active_12650 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    _D_prev_12649 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), ))
    __active_12650_nnz_count_12659 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    ___active_12650_nnz_count_12659_local_12714 = Finch.Scalar{0, Int64}(0)
    (_D_prev_12649, _active_12650, D, D_new, G, __active_12650_nnz_count_12659, ) = kernel_8d6c22f5beaf454794af4d65fb230a6b(D, source, D_new, G, _active_12650, _D_prev_12649, __active_12650_nnz_count_12659, ___active_12650_nnz_count_12659_local_12714, finch_size(D, 0))
    ___active_12650_nnz_count_12659_local_12714 = glam_release!(___active_12650_nnz_count_12659_local_12714, glam_args)
    _init_arg_12655 = glam_size(D_new, 0)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_12651 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12655[]))), Int(_init_arg_12655[])))
    _init_arg_12655 = glam_release!(_init_arg_12655, glam_args)
    __D_new_new_12651_nnz_count_12672 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_12652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_12651, _D_prev_12649, _active_12650, _changed_12652, D, G, ) = kernel_04d81638bdf544af9e4c010da5025dc1(_D_new_new_12651, _D_prev_12649, _active_12650, D, G, _changed_12652)
    _init_arg_12657 = glam_size(_active_12650, 0)
    __active_12650_alt_12656 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12657[]))), Int(_init_arg_12657[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12657[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12657 = glam_release!(_init_arg_12657, glam_args)
    __active_12650_in_dense_12658 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _D_prev_12649, _active_12650, _changed_12652, D, G, ) = kernel_d797cf6efab446cbbd322def5f5e400f(__active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _active_12650, _changed_12652, D, G, __active_12650_in_dense_12658)
    _init_arg_12670 = glam_size(_D_new_new_12651, 0)
    __D_new_new_12651_alt_12669 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_12670[]))), Int(_init_arg_12670[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_12670[])), Finch.PlusOneVector(Int64[])))
    _init_arg_12670 = glam_release!(_init_arg_12670, glam_args)
    __D_new_new_12651_in_dense_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _D_prev_12649, _active_12650, _changed_12652, D, G, ) = kernel_1b4047a731764c1dbab7d5facca52c57(__D_new_new_12651_alt_12669, __active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _D_prev_12649, _active_12650, _changed_12652, D, G, __D_new_new_12651_in_dense_12671)
    _G_stored_12677 = glam_dimension_size(G, 1)
    _G_stored_12686 = glam_dimension_size(G, 1)
    while _changed_12652[]
        _changed_12652 = glam_release!(_changed_12652, glam_args)
        __D_new_new_12651_in_dense_12671 = glam_release!(__D_new_new_12651_in_dense_12671, glam_args)
        if __active_12650_in_dense_12658[]
            __active_12650_in_dense_12658 = glam_release!(__active_12650_in_dense_12658, glam_args)
            __D_new_new_12651_size_12674 = glam_size(_D_new_new_12651, 0)
            __active_12650_stored_12675 = glam_nnz(_active_12650, __active_12650_nnz_count_12659, 0)
            _G_size_12676 = glam_size(G, 0)
            __D_new_new_12651_est_12678 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12651_use_dense_12673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_d31b6fa9d67e4030bac9740dc641c98c(__active_12650_stored_12675, _G_size_12676, _G_stored_12677, __D_new_new_12651_size_12674, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_est_12678, __D_new_new_12651_use_dense_12673)
            __D_new_new_12651_est_12678 = glam_release!(__D_new_new_12651_est_12678, glam_args)
            __D_new_new_12651_size_12674 = glam_release!(__D_new_new_12651_size_12674, glam_args)
            __active_12650_stored_12675 = glam_release!(__active_12650_stored_12675, glam_args)
            _G_size_12676 = glam_release!(_G_size_12676, glam_args)
            if __D_new_new_12651_use_dense_12673[]
                __D_new_new_12651_nnz_count_12672 = glam_release!(__D_new_new_12651_nnz_count_12672, glam_args)
                _D_new_new_12651 = glam_release!(_D_new_new_12651, glam_args)
                _D_new_new_12651 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12651_nnz_count_12672 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_new_new_12651_nnz_count_12672_local_12862 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_nnz_count_12672, ) = kernel_6e3363be49f74b619cce7eea87b941fb(_active_12650, G, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_prev_12649, _G_stored_12677, _G_stored_12686, D, _D_new_new_12651, __D_new_new_12651_nnz_count_12672, ___D_new_new_12651_nnz_count_12672_local_12862, finch_size(_active_12650, 0), finch_size(G, 1))
                ___D_new_new_12651_nnz_count_12672_local_12862 = glam_release!(___D_new_new_12651_nnz_count_12672_local_12862, glam_args)
                __D_new_new_12651_use_dense_12673 = glam_release!(__D_new_new_12651_use_dense_12673, glam_args)
                __D_new_new_12651_stored_12679 = glam_nnz(_D_new_new_12651, __D_new_new_12651_nnz_count_12672, 0)
                __D_new_new_12651_size_12680 = glam_size(_D_new_new_12651, 0)
                __D_new_new_12651_use_dense_12673 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12651_to_sparse_12681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12651_alt_12669, __D_new_new_12651_to_sparse_12681, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_60ef4c4b6e9f4eb3a2202f4250f40957(__D_new_new_12651_stored_12679, __D_new_new_12651_size_12680, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_use_dense_12673, __D_new_new_12651_to_sparse_12681)
                __D_new_new_12651_size_12680 = glam_release!(__D_new_new_12651_size_12680, glam_args)
                __D_new_new_12651_stored_12679 = glam_release!(__D_new_new_12651_stored_12679, glam_args)
                if __D_new_new_12651_to_sparse_12681[]
                    __D_new_new_12651_to_sparse_12681 = glam_release!(__D_new_new_12651_to_sparse_12681, glam_args)
                    __D_new_new_12651_alt_12669 = glam_release!(__D_new_new_12651_alt_12669, glam_args)
                    __D_new_new_12651_alt_12669 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12651, 0), ))
                    (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_47fbca5259f94fa3b0dc23db69e663a8(_D_new_new_12651, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_alt_12669, finch_size(_D_new_new_12651, 0))
                else
                    __D_new_new_12651_to_sparse_12681 = glam_release!(__D_new_new_12651_to_sparse_12681, glam_args)
                end
            else
                __D_new_new_12651_alt_12669 = glam_release!(__D_new_new_12651_alt_12669, glam_args)
                __D_new_new_12651_alt_12669 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_78c96383eb434ecdac52d97cb8aacb21(_active_12650, G, __D_new_new_12651_use_dense_12673, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, D, __D_new_new_12651_alt_12669, finch_size(_active_12650, 0), finch_size(G, 1))
            end
            __D_new_new_12651_in_dense_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_96da373828a4499db4361c4ec5da5186(__D_new_new_12651_use_dense_12673, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_in_dense_12671)
            __D_new_new_12651_use_dense_12673 = glam_release!(__D_new_new_12651_use_dense_12673, glam_args)
        else
            __active_12650_in_dense_12658 = glam_release!(__active_12650_in_dense_12658, glam_args)
            __D_new_new_12651_size_12683 = glam_size(_D_new_new_12651, 0)
            ___active_12650_alt_12656_stored_12684 = glam_dimension_size(__active_12650_alt_12656, 0)
            _G_size_12685 = glam_size(G, 0)
            __D_new_new_12651_est_12687 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_12651_use_dense_12682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12682, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_783fbfb2b762471e98cb837d92466237(___active_12650_alt_12656_stored_12684, _G_size_12685, _G_stored_12686, __D_new_new_12651_size_12683, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _active_12650, D, G, __D_new_new_12651_est_12687, __D_new_new_12651_use_dense_12682)
            ___active_12650_alt_12656_stored_12684 = glam_release!(___active_12650_alt_12656_stored_12684, glam_args)
            __D_new_new_12651_est_12687 = glam_release!(__D_new_new_12651_est_12687, glam_args)
            __D_new_new_12651_size_12683 = glam_release!(__D_new_new_12651_size_12683, glam_args)
            _G_size_12685 = glam_release!(_G_size_12685, glam_args)
            if __D_new_new_12651_use_dense_12682[]
                __D_new_new_12651_nnz_count_12672 = glam_release!(__D_new_new_12651_nnz_count_12672, glam_args)
                _D_new_new_12651 = glam_release!(_D_new_new_12651, glam_args)
                _D_new_new_12651 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(G, 1), ))
                __D_new_new_12651_nnz_count_12672 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_new_new_12651_nnz_count_12672_local_13055 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_nnz_count_12672, ) = kernel_5d1c655514884ee2a9defae3bf818883(__active_12650_alt_12656, G, __D_new_new_12651_alt_12669, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, _D_new_new_12651, __D_new_new_12651_nnz_count_12672, ___D_new_new_12651_nnz_count_12672_local_13055, finch_size(__active_12650_alt_12656, 0), finch_size(G, 1))
                ___D_new_new_12651_nnz_count_12672_local_13055 = glam_release!(___D_new_new_12651_nnz_count_12672_local_13055, glam_args)
                __D_new_new_12651_use_dense_12682 = glam_release!(__D_new_new_12651_use_dense_12682, glam_args)
                __D_new_new_12651_stored_12688 = glam_nnz(_D_new_new_12651, __D_new_new_12651_nnz_count_12672, 0)
                __D_new_new_12651_size_12689 = glam_size(_D_new_new_12651, 0)
                __D_new_new_12651_use_dense_12682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_12651_to_sparse_12690 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12651_alt_12669, __D_new_new_12651_to_sparse_12690, __D_new_new_12651_use_dense_12682, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_60ef4c4b6e9f4eb3a2202f4250f40957(__D_new_new_12651_stored_12688, __D_new_new_12651_size_12689, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_use_dense_12682, __D_new_new_12651_to_sparse_12690)
                __D_new_new_12651_size_12689 = glam_release!(__D_new_new_12651_size_12689, glam_args)
                __D_new_new_12651_stored_12688 = glam_release!(__D_new_new_12651_stored_12688, glam_args)
                if __D_new_new_12651_to_sparse_12690[]
                    __D_new_new_12651_to_sparse_12690 = glam_release!(__D_new_new_12651_to_sparse_12690, glam_args)
                    __D_new_new_12651_alt_12669 = glam_release!(__D_new_new_12651_alt_12669, glam_args)
                    __D_new_new_12651_alt_12669 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12651, 0), ))
                    (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12682, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_47fbca5259f94fa3b0dc23db69e663a8(_D_new_new_12651, __D_new_new_12651_use_dense_12682, __active_12650_alt_12656, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_alt_12669, finch_size(_D_new_new_12651, 0))
                else
                    __D_new_new_12651_to_sparse_12690 = glam_release!(__D_new_new_12651_to_sparse_12690, glam_args)
                end
            else
                __D_new_new_12651_alt_12669 = glam_release!(__D_new_new_12651_alt_12669, glam_args)
                __D_new_new_12651_alt_12669 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_12651_alt_12669, __D_new_new_12651_use_dense_12682, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_af6e2c5e255448f2bf5ba4499ef362f9(__active_12650_alt_12656, G, __D_new_new_12651_use_dense_12682, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, __D_new_new_12651_alt_12669, finch_size(__active_12650_alt_12656, 0), finch_size(G, 1))
            end
            __D_new_new_12651_in_dense_12671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_96da373828a4499db4361c4ec5da5186(__D_new_new_12651_use_dense_12682, __D_new_new_12651_alt_12669, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __D_new_new_12651_in_dense_12671)
            __D_new_new_12651_use_dense_12682 = glam_release!(__D_new_new_12651_use_dense_12682, glam_args)
        end
        if __D_new_new_12651_in_dense_12671[]
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_3024795f8b2d40a2a1c7e3368ddf80b5(D, _D_new_new_12651, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, G, finch_size(D, 0))
            __active_12650_size_12661 = glam_size(_active_12650, 0)
            _D_stored_12662 = glam_dimension_size(D, 0)
            __D_new_new_12651_stored_12663 = glam_nnz(_D_new_new_12651, __D_new_new_12651_nnz_count_12672, 0)
            __active_12650_est_12664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12650_use_dense_12660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_b4fe31c091004a52a21f71eb8e357697(_D_stored_12662, __D_new_new_12651_stored_12663, __active_12650_size_12661, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_est_12664, __active_12650_use_dense_12660)
            __D_new_new_12651_stored_12663 = glam_release!(__D_new_new_12651_stored_12663, glam_args)
            __active_12650_est_12664 = glam_release!(__active_12650_est_12664, glam_args)
            __active_12650_size_12661 = glam_release!(__active_12650_size_12661, glam_args)
            _D_stored_12662 = glam_release!(_D_stored_12662, glam_args)
            if __active_12650_use_dense_12660[]
                __active_12650_nnz_count_12659 = glam_release!(__active_12650_nnz_count_12659, glam_args)
                _active_12650 = glam_release!(_active_12650, glam_args)
                _active_12650 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_12651, 0), ))
                __active_12650_nnz_count_12659 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_12650_nnz_count_12659_local_13340 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_nnz_count_12659, ) = kernel_d7de9ba5d5264122b948bdcb1de47331(_D_new_new_12651, _D_prev_12649, D, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _G_stored_12677, _G_stored_12686, G, _active_12650, __active_12650_nnz_count_12659, ___active_12650_nnz_count_12659_local_13340, finch_size(_D_new_new_12651, 0))
                ___active_12650_nnz_count_12659_local_13340 = glam_release!(___active_12650_nnz_count_12659_local_13340, glam_args)
                __active_12650_use_dense_12660 = glam_release!(__active_12650_use_dense_12660, glam_args)
                __active_12650_stored_12665 = glam_nnz(_active_12650, __active_12650_nnz_count_12659, 0)
                __active_12650_size_12666 = glam_size(_active_12650, 0)
                __active_12650_use_dense_12660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12650_to_sparse_12667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_to_sparse_12667, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_265d300d09364b5db07310cd37976b05(__active_12650_stored_12665, __active_12650_size_12666, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_use_dense_12660, __active_12650_to_sparse_12667)
                __active_12650_size_12666 = glam_release!(__active_12650_size_12666, glam_args)
                __active_12650_stored_12665 = glam_release!(__active_12650_stored_12665, glam_args)
                if __active_12650_to_sparse_12667[]
                    __active_12650_to_sparse_12667 = glam_release!(__active_12650_to_sparse_12667, glam_args)
                    __active_12650_alt_12656 = glam_release!(__active_12650_alt_12656, glam_args)
                    __active_12650_alt_12656 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12650, 0), ))
                    (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_91b7808709564fd8af8715c36a8bda30(_active_12650, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, D, G, __active_12650_alt_12656, finch_size(_active_12650, 0))
                else
                    __active_12650_to_sparse_12667 = glam_release!(__active_12650_to_sparse_12667, glam_args)
                end
            else
                __active_12650_alt_12656 = glam_release!(__active_12650_alt_12656, glam_args)
                __active_12650_alt_12656 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_12651, 0), ))
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_221be81bd1f84980988a546ef7d98002(_D_new_new_12651, _D_prev_12649, D, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_use_dense_12660, _G_stored_12677, _G_stored_12686, _active_12650, G, __active_12650_alt_12656, finch_size(_D_new_new_12651, 0))
            end
        else
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_35cb1cfaec854da48c9f2286ba196d61(D, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, G, finch_size(D, 0))
            __active_12650_size_12661 = glam_size(_active_12650, 0)
            _D_stored_12662 = glam_dimension_size(D, 0)
            __D_new_new_12651_stored_12663 = glam_dimension_size(__D_new_new_12651_alt_12669, 0)
            __active_12650_est_12664 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_12650_use_dense_12660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_b4fe31c091004a52a21f71eb8e357697(_D_stored_12662, __D_new_new_12651_stored_12663, __active_12650_size_12661, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_est_12664, __active_12650_use_dense_12660)
            __D_new_new_12651_stored_12663 = glam_release!(__D_new_new_12651_stored_12663, glam_args)
            __active_12650_est_12664 = glam_release!(__active_12650_est_12664, glam_args)
            __active_12650_size_12661 = glam_release!(__active_12650_size_12661, glam_args)
            _D_stored_12662 = glam_release!(_D_stored_12662, glam_args)
            if __active_12650_use_dense_12660[]
                __active_12650_nnz_count_12659 = glam_release!(__active_12650_nnz_count_12659, glam_args)
                _active_12650 = glam_release!(_active_12650, glam_args)
                _active_12650 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_12651_alt_12669, 0), ))
                __active_12650_nnz_count_12659 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_12650_nnz_count_12659_local_13510 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_nnz_count_12659, ) = kernel_d6fe5c7c25454fb7bbd0d84bcf9e19c6(__D_new_new_12651_alt_12669, _D_prev_12649, D, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _G_stored_12677, _G_stored_12686, G, _active_12650, __active_12650_nnz_count_12659, ___active_12650_nnz_count_12659_local_13510, finch_size(__D_new_new_12651_alt_12669, 0))
                ___active_12650_nnz_count_12659_local_13510 = glam_release!(___active_12650_nnz_count_12659_local_13510, glam_args)
                __active_12650_use_dense_12660 = glam_release!(__active_12650_use_dense_12660, glam_args)
                __active_12650_stored_12665 = glam_nnz(_active_12650, __active_12650_nnz_count_12659, 0)
                __active_12650_size_12666 = glam_size(_active_12650, 0)
                __active_12650_use_dense_12660 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_12650_to_sparse_12667 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_to_sparse_12667, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_265d300d09364b5db07310cd37976b05(__active_12650_stored_12665, __active_12650_size_12666, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_use_dense_12660, __active_12650_to_sparse_12667)
                __active_12650_size_12666 = glam_release!(__active_12650_size_12666, glam_args)
                __active_12650_stored_12665 = glam_release!(__active_12650_stored_12665, glam_args)
                if __active_12650_to_sparse_12667[]
                    __active_12650_to_sparse_12667 = glam_release!(__active_12650_to_sparse_12667, glam_args)
                    __active_12650_alt_12656 = glam_release!(__active_12650_alt_12656, glam_args)
                    __active_12650_alt_12656 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_12650, 0), ))
                    (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_91b7808709564fd8af8715c36a8bda30(_active_12650, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, D, G, __active_12650_alt_12656, finch_size(_active_12650, 0))
                else
                    __active_12650_to_sparse_12667 = glam_release!(__active_12650_to_sparse_12667, glam_args)
                end
            else
                __active_12650_alt_12656 = glam_release!(__active_12650_alt_12656, glam_args)
                __active_12650_alt_12656 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_12651_alt_12669, 0), ))
                (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_e51faee7fde94dac9f7dbfc6ca1f2ecf(__D_new_new_12651_alt_12669, _D_prev_12649, D, __D_new_new_12651_in_dense_12671, __active_12650_use_dense_12660, _D_new_new_12651, _G_stored_12677, _G_stored_12686, _active_12650, G, __active_12650_alt_12656, finch_size(__D_new_new_12651_alt_12669, 0))
            end
        end
        __active_12650_in_dense_12658 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_in_dense_12658, __active_12650_use_dense_12660, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, ) = kernel_edaa2fd1a70b42008358ada244067e3d(__active_12650_use_dense_12660, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, D, G, __active_12650_in_dense_12658)
        if __active_12650_use_dense_12660[]
            __active_12650_use_dense_12660 = glam_release!(__active_12650_use_dense_12660, glam_args)
            _changed_12652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_12652_local_13645 = Finch.Scalar{false, Bool}(false)
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, _changed_12652, D, G, ) = kernel_7ed7c9d798d8499189b0804c29548779(_active_12650, D, _D_prev_12649, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _G_stored_12677, _G_stored_12686, G, _changed_12652, __changed_12652_local_13645, finch_size(_active_12650, 0))
            __changed_12652_local_13645 = glam_release!(__changed_12652_local_13645, glam_args)
        else
            __active_12650_use_dense_12660 = glam_release!(__active_12650_use_dense_12660, glam_args)
            _changed_12652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_12652_local_13682 = Finch.Scalar{false, Bool}(false)
            (__D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_alt_12656, __active_12650_in_dense_12658, _D_new_new_12651, _D_prev_12649, _G_stored_12677, _G_stored_12686, _active_12650, _changed_12652, D, G, ) = kernel_62131f7fe2d643218089066bbe6359aa(__active_12650_alt_12656, D, _D_prev_12649, __D_new_new_12651_alt_12669, __D_new_new_12651_in_dense_12671, __active_12650_in_dense_12658, _D_new_new_12651, _G_stored_12677, _G_stored_12686, _active_12650, G, _changed_12652, __changed_12652_local_13682, finch_size(__active_12650_alt_12656, 0))
            __changed_12652_local_13682 = glam_release!(__changed_12652_local_13682, glam_args)
        end
    end
    _changed_12652 = glam_release!(_changed_12652, glam_args)
    __active_12650_in_alt_12668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12651_in_dense_12671, __active_12650_in_alt_12668, D, ) = kernel_b288d895e0054e67afef326d3ea84a45(__active_12650_in_dense_12658, __D_new_new_12651_in_dense_12671, D, __active_12650_in_alt_12668)
    __D_new_new_12651_alt_12669 = glam_release!(__D_new_new_12651_alt_12669, glam_args)
    __D_new_new_12651_nnz_count_12672 = glam_release!(__D_new_new_12651_nnz_count_12672, glam_args)
    __active_12650_alt_12656 = glam_release!(__active_12650_alt_12656, glam_args)
    __active_12650_in_dense_12658 = glam_release!(__active_12650_in_dense_12658, glam_args)
    __active_12650_nnz_count_12659 = glam_release!(__active_12650_nnz_count_12659, glam_args)
    _D_new_new_12651 = glam_release!(_D_new_new_12651, glam_args)
    _D_prev_12649 = glam_release!(_D_prev_12649, glam_args)
    _G_stored_12677 = glam_release!(_G_stored_12677, glam_args)
    _G_stored_12686 = glam_release!(_G_stored_12686, glam_args)
    _active_12650 = glam_release!(_active_12650, glam_args)
    if __active_12650_in_alt_12668[]
        __active_12650_in_alt_12668 = glam_release!(__active_12650_in_alt_12668, glam_args)
    else
        __active_12650_in_alt_12668 = glam_release!(__active_12650_in_alt_12668, glam_args)
    end
    __D_new_new_12651_in_alt_12691 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_12651_in_alt_12691, D, ) = kernel_4cb988eb0b90475cb11e864d6b615c55(__D_new_new_12651_in_dense_12671, D, __D_new_new_12651_in_alt_12691)
    __D_new_new_12651_in_dense_12671 = glam_release!(__D_new_new_12651_in_dense_12671, glam_args)
    if __D_new_new_12651_in_alt_12691[]
        __D_new_new_12651_in_alt_12691 = glam_release!(__D_new_new_12651_in_alt_12691, glam_args)
    else
        __D_new_new_12651_in_alt_12691 = glam_release!(__D_new_new_12651_in_alt_12691, glam_args)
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
