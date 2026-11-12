module Glam_multi_source_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_nnz_count#18503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#18490_nnz_count#18503_local#18582 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#18489, #active#18490, D, D_new, G, ##active#18490_nnz_count#18503
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_9404bd7712924e3997587765fe4e383e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                v3[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(v0[v21,v20],0.0,Inf)
            end
        end
        v4 .= Inf
        v7 .= 0
        v5 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v3[v23,v22]
                    v4[v23,v22] <<Finch.initwrite(Inf)>>= v24
                    v7[] += !isequal(v24,Inf)
                    v5[v23,v22] <<Finch.initwrite(Inf)>>= v24
                end
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v5,v4,v3,v1,v2,v6
    end
end)

# block kernel 1
# arguments: #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#18491, #D_prev#18489, #active#18490, #changed#18492, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1726914e18054810940fd87102bdcfcb(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 2
# arguments: ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18492 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#18490_alt#18499, ##active#18490_in_dense#18502, #D_new_new#18491, #D_prev#18489, #active#18490, #changed#18492, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d6a3d3f633cd48338c4bf4baed9b4dfd(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 3
# arguments: ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#18492 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_in_dense#18502, #D_new_new#18491, #D_prev#18489, #active#18490, #changed#18492, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3376ea82b4ec46b0ad9ec418b6227d92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 4
# arguments: ##active#18490_stored#18526 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_stored#18527 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#18528 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_size#18524 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_size#18525 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_est#18530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_use_dense#18523 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18523, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_49bbc1ab92724559a7203bb663af5bca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v3,v10,v11,v12,v13
    end
end)

# block kernel 5
# arguments: #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_nnz_count#18522 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#18491_nnz_count#18522_local#18764 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#18491_alt#18518, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G, ##D_new_new#18491_nnz_count#18522
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_a0f29a0272fb4be18b73d639686dc7b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v8 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        for v28 = 1:v14
                            v8[v28,v25] <<min>>= (v27 + v1[v28,v26])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v8[v30,v29],Inf)
            end
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

# block kernel 6
# arguments: ##D_new_new#18491_stored#18531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18532 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_size#18533 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_size#18534 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_to_sparse#18535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_to_sparse#18535, ##D_new_new#18491_use_dense#18523, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_90b894011e714d4582ee93a56fb71e0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v13[])
        return v4,v14,v13,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 7
# arguments: #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18523, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_70746842032a444dbb2651aded87f2aa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 8
# arguments: #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18523, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_26aec1865a1a4d17ac9995424f9059f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 9
# arguments: ##D_new_new#18491_use_dense#18523 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_373f88eade454b29930bd3c02f835c33(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 10
# arguments: ###active#18490_alt#18499_size#18539 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#18490_alt#18499_stored#18540 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#18541 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_size#18537 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_size#18538 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_est#18543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_use_dense#18536 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18536, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_acdfd6ff4257447b8129ec457c95d27e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v15[] := (v14[] > (0.04 * (v4[] * v5[])))
        return v6,v15,v7,v8,v9,v10,v3,v11,v12,v13
    end
end)

# block kernel 11
# arguments: ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_nnz_count#18522 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#18491_nnz_count#18522_local#19005 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#18491_alt#18518, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G, ##D_new_new#18491_nnz_count#18522
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_6bd142622373477f9ae10a69d1c9f9d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v14)
        v8 .= Inf
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v0[v26,v25]
                    if !isequal(v27,Inf)
                        for v28 = 1:v14
                            v8[v28,v25] <<min>>= (v27 + v1[v28,v26])
                        end
                    end
                end
            end
        end
        v10 .= 0
        for v29 = 1:v11
            for v30 = 1:v14
                v10[] += !isequal(v8[v30,v29],Inf)
            end
        end
        v9 .= 0
        v9[] := v10[]
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

# block kernel 12
# arguments: ##D_new_new#18491_stored#18544 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18545 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_size#18546 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_size#18547 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_to_sparse#18548 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_to_sparse#18548, ##D_new_new#18491_use_dense#18536, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_90b894011e714d4582ee93a56fb71e0b

# block kernel 13
# arguments: #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18536, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_70746842032a444dbb2651aded87f2aa

# block kernel 14
# arguments: ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_use_dense#18536 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_use_dense#18536, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f1c634ccb39541b2a4ae24c84470ee6e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 15
# arguments: ##D_new_new#18491_use_dense#18536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_373f88eade454b29930bd3c02f835c33

# block kernel 16
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_8e89c988164b4dc1b65023d00140811a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 17
# arguments: #D_stored#18507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#18508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_size#18505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18490_size#18506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_est#18511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_da81b71a357340898e355e723c073451(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(min((v0[] * v1[]),(v2[] * v3[])),(v4[] * v5[]))
        v17[] := (v16[] > (0.04 * (v4[] * v5[])))
        return v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 18
# arguments: #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_nnz_count#18503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#18490_nnz_count#18503_local#19359 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G, ##active#18490_nnz_count#18503
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_7f2d5ea5c64c4af18bf65a6cc98fe74e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v2[v27,v26]
                    let v29 = v1[v27,v26]
                        let v30 = v0[v27,v26]
                            v9[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf)
                            v11[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf),Inf)
                        end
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
# arguments: ##active#18490_stored#18512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_stored#18513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_size#18514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18490_size#18515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_to_sparse#18516 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_to_sparse#18516, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73826ff116e34b95b0d5d4f53c94d529(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 20
# arguments: #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_46ce73a087744d04a48d6add4a5fb93b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 21
# arguments: #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_7aa9d843279b4531a0f0498a921e051a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_27c9e1f9a3204a2fa8d7499963540e18(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 23
# arguments: #D_stored#18507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#18508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#18491_stored#18510 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_size#18505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18490_size#18506 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_est#18511 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_da81b71a357340898e355e723c073451

# block kernel 24
# arguments: ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_nnz_count#18503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#18490_nnz_count#18503_local#19572 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G, ##active#18490_nnz_count#18503
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_fc6c732d582e433b8625155b1bfadde4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v2[v27,v26]
                    let v29 = v1[v27,v26]
                        let v30 = v0[v27,v26]
                            v9[v27,v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf)
                            v11[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,v28)),v28,Inf),Inf)
                        end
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
# arguments: ##active#18490_stored#18512 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_stored#18513 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#18490_size#18514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#18490_size#18515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_to_sparse#18516 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_to_sparse#18516, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_73826ff116e34b95b0d5d4f53c94d529

# block kernel 26
# arguments: #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
# reuses kernel_46ce73a087744d04a48d6add4a5fb93b

# block kernel 27
# arguments: ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_8190e0888b1d4db189a6c3782eecbce6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 28
# arguments: ##active#18490_use_dense#18504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_in_dense#18502, ##active#18490_use_dense#18504, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d28139a06c1b4ee59d444df0c8aadd9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 29
# arguments: #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#18492_local#19739 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_in_dense#18502, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, #changed#18492, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_c068ac7264af47e1b727a0ed188f41f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        v2[v28,v27] := v1[v28,v27]
                    end
                    v12[] |= !isequal(v29,Inf)
                end
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

# block kernel 30
# arguments: ##active#18490_alt#18499 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#18489 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_alt#18518 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#18491 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#18529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#18542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#18490 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#18492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#18492_local#19784 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#18491_alt#18518, ##D_new_new#18491_in_dense#18521, ##active#18490_alt#18499, ##active#18490_in_dense#18502, #D_new_new#18491, #D_prev#18489, #G_stored#18529, #G_stored#18542, #active#18490, #changed#18492, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_364e5bfa0f09459ab7be8fc609937ca7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        v2[v28,v27] := v1[v28,v27]
                    end
                    v12[] |= !isequal(v29,Inf)
                end
            end
        end
        v11 .= false
        v11[] := v12[]
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

# block kernel 31
# arguments: ##active#18490_in_dense#18502 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#18490_in_alt#18517 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_in_dense#18521, ##active#18490_in_alt#18517, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9947722e53b14f9095819cd07aa24782(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 32
# arguments: ##D_new_new#18491_in_dense#18521 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#18491_in_alt#18549 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#18491_in_alt#18549, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3a56b7cb50be4e328003b037a736ef31(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1, 1)))

function multi_source_sssp(G, S)
    local nS0, nG0, D_new, D, _active_18490, _D_prev_18489, __active_18490_nnz_count_18503, ___active_18490_nnz_count_18503_local_18582, _init_arg_18497, _init_arg_18498, _D_new_new_18491, __D_new_new_18491_nnz_count_18522, _changed_18492, _init_arg_18500, _init_arg_18501, __active_18490_alt_18499, __active_18490_in_dense_18502, _init_arg_18519, _init_arg_18520, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, _G_stored_18529, _G_stored_18542, __D_new_new_18491_size_18524, __D_new_new_18491_size_18525, __active_18490_stored_18526, __active_18490_stored_18527, _G_size_18528, __D_new_new_18491_est_18530, __D_new_new_18491_use_dense_18523, ___D_new_new_18491_nnz_count_18522_local_18764, __D_new_new_18491_stored_18531, __D_new_new_18491_stored_18532, __D_new_new_18491_size_18533, __D_new_new_18491_size_18534, __D_new_new_18491_to_sparse_18535, __D_new_new_18491_size_18537, __D_new_new_18491_size_18538, ___active_18490_alt_18499_size_18539, ___active_18490_alt_18499_stored_18540, _G_size_18541, __D_new_new_18491_est_18543, __D_new_new_18491_use_dense_18536, ___D_new_new_18491_nnz_count_18522_local_19005, __D_new_new_18491_stored_18544, __D_new_new_18491_stored_18545, __D_new_new_18491_size_18546, __D_new_new_18491_size_18547, __D_new_new_18491_to_sparse_18548, __active_18490_size_18505, __active_18490_size_18506, _D_stored_18507, _D_stored_18508, __D_new_new_18491_stored_18509, __D_new_new_18491_stored_18510, __active_18490_est_18511, __active_18490_use_dense_18504, ___active_18490_nnz_count_18503_local_19359, __active_18490_stored_18512, __active_18490_stored_18513, __active_18490_size_18514, __active_18490_size_18515, __active_18490_to_sparse_18516, ___active_18490_nnz_count_18503_local_19572, __changed_18492_local_19739, __changed_18492_local_19784, __active_18490_in_alt_18517, __D_new_new_18491_in_alt_18549
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _active_18490 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _D_prev_18489 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    __active_18490_nnz_count_18503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    ___active_18490_nnz_count_18503_local_18582 = Finch.Scalar{0, Int64}(0)
    (_D_prev_18489, _active_18490, D, D_new, G, __active_18490_nnz_count_18503, ) = kernel_9404bd7712924e3997587765fe4e383e(S, D_new, G, D, _active_18490, _D_prev_18489, __active_18490_nnz_count_18503, ___active_18490_nnz_count_18503_local_18582, finch_size(S, 0), finch_size(S, 1))
    ___active_18490_nnz_count_18503_local_18582 = glam_release!(___active_18490_nnz_count_18503_local_18582, glam_args)
    _init_arg_18497 = glam_size(D_new, 0)
    _init_arg_18498 = glam_size(D_new, 1)
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_18491 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18497[]) * Int(_init_arg_18498[]))), Int(_init_arg_18498[])), Int(_init_arg_18497[])))
    _init_arg_18497 = glam_release!(_init_arg_18497, glam_args)
    _init_arg_18498 = glam_release!(_init_arg_18498, glam_args)
    __D_new_new_18491_nnz_count_18522 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_18492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (_D_new_new_18491, _D_prev_18489, _active_18490, _changed_18492, D, G, ) = kernel_1726914e18054810940fd87102bdcfcb(_D_new_new_18491, _D_prev_18489, _active_18490, D, G, _changed_18492)
    _init_arg_18500 = glam_size(_active_18490, 0)
    _init_arg_18501 = glam_size(_active_18490, 1)
    __active_18490_alt_18499 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18500[]) * Int(_init_arg_18501[]))), Int(_init_arg_18501[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18500[]) + 1)), zeros(Bool, Int(_init_arg_18500[]) * Int(_init_arg_18501[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18500[])))
    _init_arg_18500 = glam_release!(_init_arg_18500, glam_args)
    _init_arg_18501 = glam_release!(_init_arg_18501, glam_args)
    __active_18490_in_dense_18502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _D_prev_18489, _active_18490, _changed_18492, D, G, ) = kernel_d6a3d3f633cd48338c4bf4baed9b4dfd(__active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _active_18490, _changed_18492, D, G, __active_18490_in_dense_18502)
    _init_arg_18519 = glam_size(_D_new_new_18491, 0)
    _init_arg_18520 = glam_size(_D_new_new_18491, 1)
    __D_new_new_18491_alt_18518 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_18519[]) * Int(_init_arg_18520[]))), Int(_init_arg_18520[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_18519[]) + 1)), zeros(Bool, Int(_init_arg_18519[]) * Int(_init_arg_18520[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_18519[])))
    _init_arg_18519 = glam_release!(_init_arg_18519, glam_args)
    _init_arg_18520 = glam_release!(_init_arg_18520, glam_args)
    __D_new_new_18491_in_dense_18521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _D_prev_18489, _active_18490, _changed_18492, D, G, ) = kernel_3376ea82b4ec46b0ad9ec418b6227d92(__D_new_new_18491_alt_18518, __active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _D_prev_18489, _active_18490, _changed_18492, D, G, __D_new_new_18491_in_dense_18521)
    _G_stored_18529 = glam_dimension_size(G, 1)
    _G_stored_18542 = glam_dimension_size(G, 1)
    while _changed_18492[]
        _changed_18492 = glam_release!(_changed_18492, glam_args)
        __D_new_new_18491_in_dense_18521 = glam_release!(__D_new_new_18491_in_dense_18521, glam_args)
        if __active_18490_in_dense_18502[]
            __active_18490_in_dense_18502 = glam_release!(__active_18490_in_dense_18502, glam_args)
            __D_new_new_18491_size_18524 = glam_size(_D_new_new_18491, 0)
            __D_new_new_18491_size_18525 = glam_size(_D_new_new_18491, 1)
            __active_18490_stored_18526 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 0)
            __active_18490_stored_18527 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 1)
            _G_size_18528 = glam_size(G, 0)
            __D_new_new_18491_est_18530 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_18491_use_dense_18523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_49bbc1ab92724559a7203bb663af5bca(__active_18490_stored_18526, __active_18490_stored_18527, _G_size_18528, _G_stored_18529, __D_new_new_18491_size_18524, __D_new_new_18491_size_18525, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_est_18530, __D_new_new_18491_use_dense_18523)
            __D_new_new_18491_est_18530 = glam_release!(__D_new_new_18491_est_18530, glam_args)
            __D_new_new_18491_size_18524 = glam_release!(__D_new_new_18491_size_18524, glam_args)
            __D_new_new_18491_size_18525 = glam_release!(__D_new_new_18491_size_18525, glam_args)
            __active_18490_stored_18526 = glam_release!(__active_18490_stored_18526, glam_args)
            __active_18490_stored_18527 = glam_release!(__active_18490_stored_18527, glam_args)
            _G_size_18528 = glam_release!(_G_size_18528, glam_args)
            if __D_new_new_18491_use_dense_18523[]
                __D_new_new_18491_nnz_count_18522 = glam_release!(__D_new_new_18491_nnz_count_18522, glam_args)
                _D_new_new_18491 = glam_release!(_D_new_new_18491, glam_args)
                _D_new_new_18491 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_18490, 0), finch_size(G, 1), ))
                __D_new_new_18491_nnz_count_18522 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_new_new_18491_nnz_count_18522_local_18764 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_nnz_count_18522, ) = kernel_a0f29a0272fb4be18b73d639686dc7b3(_active_18490, G, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_prev_18489, _G_stored_18529, _G_stored_18542, D, _D_new_new_18491, __D_new_new_18491_nnz_count_18522, ___D_new_new_18491_nnz_count_18522_local_18764, finch_size(_active_18490, 0), finch_size(_active_18490, 1), finch_size(G, 1))
                ___D_new_new_18491_nnz_count_18522_local_18764 = glam_release!(___D_new_new_18491_nnz_count_18522_local_18764, glam_args)
                __D_new_new_18491_use_dense_18523 = glam_release!(__D_new_new_18491_use_dense_18523, glam_args)
                __D_new_new_18491_stored_18531 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 0)
                __D_new_new_18491_stored_18532 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 1)
                __D_new_new_18491_size_18533 = glam_size(_D_new_new_18491, 0)
                __D_new_new_18491_size_18534 = glam_size(_D_new_new_18491, 1)
                __D_new_new_18491_use_dense_18523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_18491_to_sparse_18535 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18491_alt_18518, __D_new_new_18491_to_sparse_18535, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_90b894011e714d4582ee93a56fb71e0b(__D_new_new_18491_stored_18531, __D_new_new_18491_stored_18532, __D_new_new_18491_size_18533, __D_new_new_18491_size_18534, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_use_dense_18523, __D_new_new_18491_to_sparse_18535)
                __D_new_new_18491_size_18533 = glam_release!(__D_new_new_18491_size_18533, glam_args)
                __D_new_new_18491_size_18534 = glam_release!(__D_new_new_18491_size_18534, glam_args)
                __D_new_new_18491_stored_18531 = glam_release!(__D_new_new_18491_stored_18531, glam_args)
                __D_new_new_18491_stored_18532 = glam_release!(__D_new_new_18491_stored_18532, glam_args)
                if __D_new_new_18491_to_sparse_18535[]
                    __D_new_new_18491_to_sparse_18535 = glam_release!(__D_new_new_18491_to_sparse_18535, glam_args)
                    __D_new_new_18491_alt_18518 = glam_release!(__D_new_new_18491_alt_18518, glam_args)
                    __D_new_new_18491_alt_18518 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1), ))
                    (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_70746842032a444dbb2651aded87f2aa(_D_new_new_18491, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_alt_18518, finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1))
                else
                    __D_new_new_18491_to_sparse_18535 = glam_release!(__D_new_new_18491_to_sparse_18535, glam_args)
                end
            else
                __D_new_new_18491_alt_18518 = glam_release!(__D_new_new_18491_alt_18518, glam_args)
                __D_new_new_18491_alt_18518 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18490, 0), finch_size(G, 1), ))
                (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_26aec1865a1a4d17ac9995424f9059f8(_active_18490, G, __D_new_new_18491_use_dense_18523, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, D, __D_new_new_18491_alt_18518, finch_size(_active_18490, 0), finch_size(_active_18490, 1), finch_size(G, 1))
            end
            __D_new_new_18491_in_dense_18521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_373f88eade454b29930bd3c02f835c33(__D_new_new_18491_use_dense_18523, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_in_dense_18521)
            __D_new_new_18491_use_dense_18523 = glam_release!(__D_new_new_18491_use_dense_18523, glam_args)
        else
            __active_18490_in_dense_18502 = glam_release!(__active_18490_in_dense_18502, glam_args)
            __D_new_new_18491_size_18537 = glam_size(_D_new_new_18491, 0)
            __D_new_new_18491_size_18538 = glam_size(_D_new_new_18491, 1)
            ___active_18490_alt_18499_size_18539 = glam_size(__active_18490_alt_18499, 0)
            ___active_18490_alt_18499_stored_18540 = glam_dimension_size(__active_18490_alt_18499, 1)
            _G_size_18541 = glam_size(G, 0)
            __D_new_new_18491_est_18543 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_18491_use_dense_18536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18536, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_acdfd6ff4257447b8129ec457c95d27e(___active_18490_alt_18499_size_18539, ___active_18490_alt_18499_stored_18540, _G_size_18541, _G_stored_18542, __D_new_new_18491_size_18537, __D_new_new_18491_size_18538, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _active_18490, D, G, __D_new_new_18491_est_18543, __D_new_new_18491_use_dense_18536)
            ___active_18490_alt_18499_size_18539 = glam_release!(___active_18490_alt_18499_size_18539, glam_args)
            ___active_18490_alt_18499_stored_18540 = glam_release!(___active_18490_alt_18499_stored_18540, glam_args)
            __D_new_new_18491_est_18543 = glam_release!(__D_new_new_18491_est_18543, glam_args)
            __D_new_new_18491_size_18537 = glam_release!(__D_new_new_18491_size_18537, glam_args)
            __D_new_new_18491_size_18538 = glam_release!(__D_new_new_18491_size_18538, glam_args)
            _G_size_18541 = glam_release!(_G_size_18541, glam_args)
            if __D_new_new_18491_use_dense_18536[]
                __D_new_new_18491_nnz_count_18522 = glam_release!(__D_new_new_18491_nnz_count_18522, glam_args)
                _D_new_new_18491 = glam_release!(_D_new_new_18491, glam_args)
                _D_new_new_18491 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_18490_alt_18499, 0), finch_size(G, 1), ))
                __D_new_new_18491_nnz_count_18522 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_new_new_18491_nnz_count_18522_local_19005 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_nnz_count_18522, ) = kernel_6bd142622373477f9ae10a69d1c9f9d7(__active_18490_alt_18499, G, __D_new_new_18491_alt_18518, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, _D_new_new_18491, __D_new_new_18491_nnz_count_18522, ___D_new_new_18491_nnz_count_18522_local_19005, finch_size(__active_18490_alt_18499, 0), finch_size(__active_18490_alt_18499, 1), finch_size(G, 1))
                ___D_new_new_18491_nnz_count_18522_local_19005 = glam_release!(___D_new_new_18491_nnz_count_18522_local_19005, glam_args)
                __D_new_new_18491_use_dense_18536 = glam_release!(__D_new_new_18491_use_dense_18536, glam_args)
                __D_new_new_18491_stored_18544 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 0)
                __D_new_new_18491_stored_18545 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 1)
                __D_new_new_18491_size_18546 = glam_size(_D_new_new_18491, 0)
                __D_new_new_18491_size_18547 = glam_size(_D_new_new_18491, 1)
                __D_new_new_18491_use_dense_18536 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_18491_to_sparse_18548 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18491_alt_18518, __D_new_new_18491_to_sparse_18548, __D_new_new_18491_use_dense_18536, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_90b894011e714d4582ee93a56fb71e0b(__D_new_new_18491_stored_18544, __D_new_new_18491_stored_18545, __D_new_new_18491_size_18546, __D_new_new_18491_size_18547, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_use_dense_18536, __D_new_new_18491_to_sparse_18548)
                __D_new_new_18491_size_18546 = glam_release!(__D_new_new_18491_size_18546, glam_args)
                __D_new_new_18491_size_18547 = glam_release!(__D_new_new_18491_size_18547, glam_args)
                __D_new_new_18491_stored_18544 = glam_release!(__D_new_new_18491_stored_18544, glam_args)
                __D_new_new_18491_stored_18545 = glam_release!(__D_new_new_18491_stored_18545, glam_args)
                if __D_new_new_18491_to_sparse_18548[]
                    __D_new_new_18491_to_sparse_18548 = glam_release!(__D_new_new_18491_to_sparse_18548, glam_args)
                    __D_new_new_18491_alt_18518 = glam_release!(__D_new_new_18491_alt_18518, glam_args)
                    __D_new_new_18491_alt_18518 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1), ))
                    (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18536, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_70746842032a444dbb2651aded87f2aa(_D_new_new_18491, __D_new_new_18491_use_dense_18536, __active_18490_alt_18499, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_alt_18518, finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1))
                else
                    __D_new_new_18491_to_sparse_18548 = glam_release!(__D_new_new_18491_to_sparse_18548, glam_args)
                end
            else
                __D_new_new_18491_alt_18518 = glam_release!(__D_new_new_18491_alt_18518, glam_args)
                __D_new_new_18491_alt_18518 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__active_18490_alt_18499, 0), finch_size(G, 1), ))
                (__D_new_new_18491_alt_18518, __D_new_new_18491_use_dense_18536, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_f1c634ccb39541b2a4ae24c84470ee6e(__active_18490_alt_18499, G, __D_new_new_18491_use_dense_18536, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, __D_new_new_18491_alt_18518, finch_size(__active_18490_alt_18499, 0), finch_size(__active_18490_alt_18499, 1), finch_size(G, 1))
            end
            __D_new_new_18491_in_dense_18521 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_373f88eade454b29930bd3c02f835c33(__D_new_new_18491_use_dense_18536, __D_new_new_18491_alt_18518, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __D_new_new_18491_in_dense_18521)
            __D_new_new_18491_use_dense_18536 = glam_release!(__D_new_new_18491_use_dense_18536, glam_args)
        end
        if __D_new_new_18491_in_dense_18521[]
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_8e89c988164b4dc1b65023d00140811a(D, _D_new_new_18491, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, G, finch_size(D, 0), finch_size(D, 1))
            __active_18490_size_18505 = glam_size(_active_18490, 0)
            __active_18490_size_18506 = glam_size(_active_18490, 1)
            _D_stored_18507 = glam_dimension_size(D, 0)
            _D_stored_18508 = glam_dimension_size(D, 1)
            __D_new_new_18491_stored_18509 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 0)
            __D_new_new_18491_stored_18510 = glam_nnz(_D_new_new_18491, __D_new_new_18491_nnz_count_18522, 1)
            __active_18490_est_18511 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_18490_use_dense_18504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_da81b71a357340898e355e723c073451(_D_stored_18507, _D_stored_18508, __D_new_new_18491_stored_18509, __D_new_new_18491_stored_18510, __active_18490_size_18505, __active_18490_size_18506, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_est_18511, __active_18490_use_dense_18504)
            __D_new_new_18491_stored_18509 = glam_release!(__D_new_new_18491_stored_18509, glam_args)
            __D_new_new_18491_stored_18510 = glam_release!(__D_new_new_18491_stored_18510, glam_args)
            __active_18490_est_18511 = glam_release!(__active_18490_est_18511, glam_args)
            __active_18490_size_18505 = glam_release!(__active_18490_size_18505, glam_args)
            __active_18490_size_18506 = glam_release!(__active_18490_size_18506, glam_args)
            _D_stored_18507 = glam_release!(_D_stored_18507, glam_args)
            _D_stored_18508 = glam_release!(_D_stored_18508, glam_args)
            if __active_18490_use_dense_18504[]
                __active_18490_nnz_count_18503 = glam_release!(__active_18490_nnz_count_18503, glam_args)
                _active_18490 = glam_release!(_active_18490, glam_args)
                _active_18490 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1), ))
                __active_18490_nnz_count_18503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_18490_nnz_count_18503_local_19359 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_nnz_count_18503, ) = kernel_7f2d5ea5c64c4af18bf65a6cc98fe74e(_D_new_new_18491, _D_prev_18489, D, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _G_stored_18529, _G_stored_18542, G, _active_18490, __active_18490_nnz_count_18503, ___active_18490_nnz_count_18503_local_19359, finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1))
                ___active_18490_nnz_count_18503_local_19359 = glam_release!(___active_18490_nnz_count_18503_local_19359, glam_args)
                __active_18490_use_dense_18504 = glam_release!(__active_18490_use_dense_18504, glam_args)
                __active_18490_stored_18512 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 0)
                __active_18490_stored_18513 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 1)
                __active_18490_size_18514 = glam_size(_active_18490, 0)
                __active_18490_size_18515 = glam_size(_active_18490, 1)
                __active_18490_use_dense_18504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_18490_to_sparse_18516 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_to_sparse_18516, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_73826ff116e34b95b0d5d4f53c94d529(__active_18490_stored_18512, __active_18490_stored_18513, __active_18490_size_18514, __active_18490_size_18515, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_use_dense_18504, __active_18490_to_sparse_18516)
                __active_18490_size_18514 = glam_release!(__active_18490_size_18514, glam_args)
                __active_18490_size_18515 = glam_release!(__active_18490_size_18515, glam_args)
                __active_18490_stored_18512 = glam_release!(__active_18490_stored_18512, glam_args)
                __active_18490_stored_18513 = glam_release!(__active_18490_stored_18513, glam_args)
                if __active_18490_to_sparse_18516[]
                    __active_18490_to_sparse_18516 = glam_release!(__active_18490_to_sparse_18516, glam_args)
                    __active_18490_alt_18499 = glam_release!(__active_18490_alt_18499, glam_args)
                    __active_18490_alt_18499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18490, 0), finch_size(_active_18490, 1), ))
                    (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_46ce73a087744d04a48d6add4a5fb93b(_active_18490, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, D, G, __active_18490_alt_18499, finch_size(_active_18490, 0), finch_size(_active_18490, 1))
                else
                    __active_18490_to_sparse_18516 = glam_release!(__active_18490_to_sparse_18516, glam_args)
                end
            else
                __active_18490_alt_18499 = glam_release!(__active_18490_alt_18499, glam_args)
                __active_18490_alt_18499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1), ))
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_7aa9d843279b4531a0f0498a921e051a(_D_new_new_18491, _D_prev_18489, D, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_use_dense_18504, _G_stored_18529, _G_stored_18542, _active_18490, G, __active_18490_alt_18499, finch_size(_D_new_new_18491, 0), finch_size(_D_new_new_18491, 1))
            end
        else
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_27c9e1f9a3204a2fa8d7499963540e18(D, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, G, finch_size(D, 0), finch_size(D, 1))
            __active_18490_size_18505 = glam_size(_active_18490, 0)
            __active_18490_size_18506 = glam_size(_active_18490, 1)
            _D_stored_18507 = glam_dimension_size(D, 0)
            _D_stored_18508 = glam_dimension_size(D, 1)
            __D_new_new_18491_stored_18509 = glam_dimension_size(__D_new_new_18491_alt_18518, 0)
            __D_new_new_18491_stored_18510 = glam_dimension_size(__D_new_new_18491_alt_18518, 1)
            __active_18490_est_18511 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_18490_use_dense_18504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_da81b71a357340898e355e723c073451(_D_stored_18507, _D_stored_18508, __D_new_new_18491_stored_18509, __D_new_new_18491_stored_18510, __active_18490_size_18505, __active_18490_size_18506, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_est_18511, __active_18490_use_dense_18504)
            __D_new_new_18491_stored_18509 = glam_release!(__D_new_new_18491_stored_18509, glam_args)
            __D_new_new_18491_stored_18510 = glam_release!(__D_new_new_18491_stored_18510, glam_args)
            __active_18490_est_18511 = glam_release!(__active_18490_est_18511, glam_args)
            __active_18490_size_18505 = glam_release!(__active_18490_size_18505, glam_args)
            __active_18490_size_18506 = glam_release!(__active_18490_size_18506, glam_args)
            _D_stored_18507 = glam_release!(_D_stored_18507, glam_args)
            _D_stored_18508 = glam_release!(_D_stored_18508, glam_args)
            if __active_18490_use_dense_18504[]
                __active_18490_nnz_count_18503 = glam_release!(__active_18490_nnz_count_18503, glam_args)
                _active_18490 = glam_release!(_active_18490, glam_args)
                _active_18490 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_18491_alt_18518, 0), finch_size(__D_new_new_18491_alt_18518, 1), ))
                __active_18490_nnz_count_18503 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___active_18490_nnz_count_18503_local_19572 = Finch.Scalar{0, Int64}(0)
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_nnz_count_18503, ) = kernel_fc6c732d582e433b8625155b1bfadde4(__D_new_new_18491_alt_18518, _D_prev_18489, D, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _G_stored_18529, _G_stored_18542, G, _active_18490, __active_18490_nnz_count_18503, ___active_18490_nnz_count_18503_local_19572, finch_size(__D_new_new_18491_alt_18518, 0), finch_size(__D_new_new_18491_alt_18518, 1))
                ___active_18490_nnz_count_18503_local_19572 = glam_release!(___active_18490_nnz_count_18503_local_19572, glam_args)
                __active_18490_use_dense_18504 = glam_release!(__active_18490_use_dense_18504, glam_args)
                __active_18490_stored_18512 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 0)
                __active_18490_stored_18513 = glam_nnz(_active_18490, __active_18490_nnz_count_18503, 1)
                __active_18490_size_18514 = glam_size(_active_18490, 0)
                __active_18490_size_18515 = glam_size(_active_18490, 1)
                __active_18490_use_dense_18504 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_18490_to_sparse_18516 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_to_sparse_18516, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_73826ff116e34b95b0d5d4f53c94d529(__active_18490_stored_18512, __active_18490_stored_18513, __active_18490_size_18514, __active_18490_size_18515, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_use_dense_18504, __active_18490_to_sparse_18516)
                __active_18490_size_18514 = glam_release!(__active_18490_size_18514, glam_args)
                __active_18490_size_18515 = glam_release!(__active_18490_size_18515, glam_args)
                __active_18490_stored_18512 = glam_release!(__active_18490_stored_18512, glam_args)
                __active_18490_stored_18513 = glam_release!(__active_18490_stored_18513, glam_args)
                if __active_18490_to_sparse_18516[]
                    __active_18490_to_sparse_18516 = glam_release!(__active_18490_to_sparse_18516, glam_args)
                    __active_18490_alt_18499 = glam_release!(__active_18490_alt_18499, glam_args)
                    __active_18490_alt_18499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_18490, 0), finch_size(_active_18490, 1), ))
                    (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_46ce73a087744d04a48d6add4a5fb93b(_active_18490, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, D, G, __active_18490_alt_18499, finch_size(_active_18490, 0), finch_size(_active_18490, 1))
                else
                    __active_18490_to_sparse_18516 = glam_release!(__active_18490_to_sparse_18516, glam_args)
                end
            else
                __active_18490_alt_18499 = glam_release!(__active_18490_alt_18499, glam_args)
                __active_18490_alt_18499 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_18491_alt_18518, 0), finch_size(__D_new_new_18491_alt_18518, 1), ))
                (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_8190e0888b1d4db189a6c3782eecbce6(__D_new_new_18491_alt_18518, _D_prev_18489, D, __D_new_new_18491_in_dense_18521, __active_18490_use_dense_18504, _D_new_new_18491, _G_stored_18529, _G_stored_18542, _active_18490, G, __active_18490_alt_18499, finch_size(__D_new_new_18491_alt_18518, 0), finch_size(__D_new_new_18491_alt_18518, 1))
            end
        end
        __active_18490_in_dense_18502 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_in_dense_18502, __active_18490_use_dense_18504, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, ) = kernel_d28139a06c1b4ee59d444df0c8aadd9b(__active_18490_use_dense_18504, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, D, G, __active_18490_in_dense_18502)
        if __active_18490_use_dense_18504[]
            __active_18490_use_dense_18504 = glam_release!(__active_18490_use_dense_18504, glam_args)
            _changed_18492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_18492_local_19739 = Finch.Scalar{false, Bool}(false)
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, _changed_18492, D, G, ) = kernel_c068ac7264af47e1b727a0ed188f41f8(_active_18490, D, _D_prev_18489, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _G_stored_18529, _G_stored_18542, G, _changed_18492, __changed_18492_local_19739, finch_size(_active_18490, 0), finch_size(_active_18490, 1))
            __changed_18492_local_19739 = glam_release!(__changed_18492_local_19739, glam_args)
        else
            __active_18490_use_dense_18504 = glam_release!(__active_18490_use_dense_18504, glam_args)
            _changed_18492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_18492_local_19784 = Finch.Scalar{false, Bool}(false)
            (__D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_alt_18499, __active_18490_in_dense_18502, _D_new_new_18491, _D_prev_18489, _G_stored_18529, _G_stored_18542, _active_18490, _changed_18492, D, G, ) = kernel_364e5bfa0f09459ab7be8fc609937ca7(__active_18490_alt_18499, D, _D_prev_18489, __D_new_new_18491_alt_18518, __D_new_new_18491_in_dense_18521, __active_18490_in_dense_18502, _D_new_new_18491, _G_stored_18529, _G_stored_18542, _active_18490, G, _changed_18492, __changed_18492_local_19784, finch_size(__active_18490_alt_18499, 0), finch_size(__active_18490_alt_18499, 1))
            __changed_18492_local_19784 = glam_release!(__changed_18492_local_19784, glam_args)
        end
    end
    _changed_18492 = glam_release!(_changed_18492, glam_args)
    __active_18490_in_alt_18517 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18491_in_dense_18521, __active_18490_in_alt_18517, D, ) = kernel_9947722e53b14f9095819cd07aa24782(__active_18490_in_dense_18502, __D_new_new_18491_in_dense_18521, D, __active_18490_in_alt_18517)
    __D_new_new_18491_alt_18518 = glam_release!(__D_new_new_18491_alt_18518, glam_args)
    __D_new_new_18491_nnz_count_18522 = glam_release!(__D_new_new_18491_nnz_count_18522, glam_args)
    __active_18490_alt_18499 = glam_release!(__active_18490_alt_18499, glam_args)
    __active_18490_in_dense_18502 = glam_release!(__active_18490_in_dense_18502, glam_args)
    __active_18490_nnz_count_18503 = glam_release!(__active_18490_nnz_count_18503, glam_args)
    _D_new_new_18491 = glam_release!(_D_new_new_18491, glam_args)
    _D_prev_18489 = glam_release!(_D_prev_18489, glam_args)
    _G_stored_18529 = glam_release!(_G_stored_18529, glam_args)
    _G_stored_18542 = glam_release!(_G_stored_18542, glam_args)
    _active_18490 = glam_release!(_active_18490, glam_args)
    if __active_18490_in_alt_18517[]
        __active_18490_in_alt_18517 = glam_release!(__active_18490_in_alt_18517, glam_args)
    else
        __active_18490_in_alt_18517 = glam_release!(__active_18490_in_alt_18517, glam_args)
    end
    __D_new_new_18491_in_alt_18549 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_18491_in_alt_18549, D, ) = kernel_3a56b7cb50be4e328003b037a736ef31(__D_new_new_18491_in_dense_18521, D, __D_new_new_18491_in_alt_18549)
    __D_new_new_18491_in_dense_18521 = glam_release!(__D_new_new_18491_in_dense_18521, glam_args)
    if __D_new_new_18491_in_alt_18549[]
        __D_new_new_18491_in_alt_18549 = glam_release!(__D_new_new_18491_in_alt_18549, glam_args)
    else
        __D_new_new_18491_in_alt_18549 = glam_release!(__D_new_new_18491_in_alt_18549, glam_args)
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
