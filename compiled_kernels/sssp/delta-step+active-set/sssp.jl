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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#1537 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1538 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#1537_local#1739 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#1538, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{true, Bool}(true)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_c57364ad8e564797ac629f05da37c67f(v0,v1,v2,v3,v4,v5,v6,v8,v9)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v6 .= true
        for v11 = 1:v8
            for v12 = 1:v9
                v6[] &= (0 <= v2[v12,v11])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v6[]
        return v5,v0,v3,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#1510_local#1754 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#1509, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_b815e65e4886435cab01857cd3f1169e(v0,v1,v2,v3,v4,v5)
        v2[] := 2.0
        v4 .= Inf
        for v8 = 1:v5
            v4[] <<min>>= v0[v8]
        end
        v3 .= Inf
        v3[] := v4[]
        return v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1512 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#1519 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#1536 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#1509_local#1802 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#1519_local#1805 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#1511, #condition#1536, #delta#1509, #init_arg#1512, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{true, Bool}(true)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_def2a59f383e47048762e7d0c5ae8370(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v8 .= 0.0
        v8[] := v1[]
        v9 .= true
        for v14 = 1:v10
            for v15 = 1:v11
                let v16 = v0[v15,v14]
                    v9[] &= Finch.or(isequal(v16,Inf),!((v8[] <= v16)))
                end
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v9[]
        return v2,v7,v1,v3,v4,v5,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1524 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1521 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1526 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#1511, #D_reached#1524, #bucket#1520, #condition#1526, #delta#1509, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_90f86bc413d147ecb9e37e0bf334efc7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1548 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_in_dense#1571 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_nnz_count#1572 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1522_local#1905 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#1908 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1540_nnz_count#1572_local#1911 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_in_dense#1571, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #changed#1548, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G, ##active#1540_nnz_count#1572
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_0218d32816f04304803027d08ba47ea2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v10[]
        v19 .= 0.0
        v19[] := v11[]
        v18[] := (v0[] + (v1[] * v2[]))
        v19[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v20 .= 0
        v13 .= Inf
        for v29 = 1:v21
            let v30 = v3[v29]
                v12[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf)
                v20[] += !isequal(ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf),Inf)
                v13[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v18[]),(v30 < v19[])),v30,Inf)
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        v10 .= 0.0
        v10[] := v18[]
        v11 .= 0.0
        v11[] := v19[]
        v17 .= 0
        v17[] := v20[]
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

# block kernel 5
# arguments: ##active#1540_stored#1587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#1588 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_size#1586 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_est#1590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_use_dense#1585 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1585, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8808eef29b5d4a4e9ae07359b173e0bd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 6
# arguments: #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_nnz_count#1584 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1524_new#1547_nnz_count#1584_local#2033 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G, ###D_reached#1524_new#1547_nnz_count#1584
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_82145befc45d4fa5973f83b09dcada26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    for v26 = 1:v18
                        v13[v26] <<min>>= (v25 + v1[v26,v24])
                    end
                end
            end
        end
        v15 .= 0
        for v27 = 1:v18
            v15[] += !isequal(v13[v27],Inf)
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 7
# arguments: ###D_reached#1524_new#1547_stored#1591 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_size#1592 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_use_dense#1585 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_to_sparse#1593 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_to_sparse#1593, ###D_reached#1524_new#1547_use_dense#1585, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b05d578100114c4a9db4753e722cf53c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_use_dense#1585 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1585, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_739cbb1c022849abbee0467a9fcb7c1d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    v14[v23] <<Finch.initwrite(Inf)>>= v24
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_use_dense#1585 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1585, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_0b203dfd43b14577acc09946a0903e13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 10
# arguments: ###D_reached#1524_new#1547_use_dense#1585 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0c95a4f63bdb430dbc532c13c21c3fd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: ###active#1540_alt#1569_stored#1596 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#1597 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_size#1595 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_est#1599 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_use_dense#1594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1594, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d1df369d5a45474e9859faa2cb30a188(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 12
# arguments: ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_nnz_count#1584 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1524_new#1547_nnz_count#1584_local#2286 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G, ###D_reached#1524_new#1547_nnz_count#1584
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_97f64efa2a0541faaaa11619c68ed3d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    for v26 = 1:v18
                        v13[v26] <<min>>= (v25 + v1[v26,v24])
                    end
                end
            end
        end
        v15 .= 0
        for v27 = 1:v18
            v15[] += !isequal(v13[v27],Inf)
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 13
# arguments: ###D_reached#1524_new#1547_stored#1600 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_size#1601 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_use_dense#1594 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_to_sparse#1602 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_to_sparse#1602, ###D_reached#1524_new#1547_use_dense#1594, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_b05d578100114c4a9db4753e722cf53c

# block kernel 14
# arguments: ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_use_dense#1594 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1594, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_739cbb1c022849abbee0467a9fcb7c1d

# block kernel 15
# arguments: ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_use_dense#1594 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_use_dense#1594, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_d82a4b897a0749a4980501fc90e8a337(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v14 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        let v26 = v1[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v14[v25] <<min>>= (v24 + v26)
                            end
                        end
                    end
                end
            end
        end
        return v14,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1
    end
end)

# block kernel 16
# arguments: ###D_reached#1524_new#1547_use_dense#1594 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_0c95a4f63bdb430dbc532c13c21c3fd5

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_a3fd079a92574097ac3c4072fb5bdcc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 18
# arguments: ###D_reached#1524_new#1547_stored#1575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_size#1574 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_est#1576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f8cb41b5c3ce4ce78f9fd4db22a2fcdf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 19
# arguments: ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_nnz_count#1572 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1522_local#2659 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#2662 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1540_nnz_count#1572_local#2665 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G, ##active#1540_nnz_count#1572
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_59e92649c17340e0898f484c0fe88e86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v27 = 1:v19
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf)
                        v18[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v18[]
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

# block kernel 20
# arguments: ##active#1540_stored#1577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_size#1578 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_to_sparse#1579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_to_sparse#1579, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_57de5144190045e882a3914953f3c4de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 21
# arguments: #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_e10ac76e5f664d38bb9c12d06a65f111(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v15[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1522_local#2709 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#2712 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_3fcb849a94fd40409897ce13210981be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v26 = 1:v18
            let v27 = v2[v26]
                let v28 = v1[v26]
                    let v29 = v0[v26]
                        if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf),Inf)
                            v15[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_c3cfd31705cc4681950804bb3d138cda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 24
# arguments: ###D_reached#1524_new#1547_stored#1575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_size#1574 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_est#1576 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_f8cb41b5c3ce4ce78f9fd4db22a2fcdf

# block kernel 25
# arguments: ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_nnz_count#1572 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1522_local#2889 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#2892 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1540_nnz_count#1572_local#2895 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G, ##active#1540_nnz_count#1572
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_9ce7ead9eeb34d508caf3e05acd95e68(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v27 = 1:v19
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v14[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf)
                        v18[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf))),ifelse(Finch.and((v28 >= v16[]),(v28 < v17[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v18[]
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

# block kernel 26
# arguments: ##active#1540_stored#1577 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1540_size#1578 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1540_to_sparse#1579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_to_sparse#1579, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_57de5144190045e882a3914953f3c4de

# block kernel 27
# arguments: #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
# reuses kernel_e10ac76e5f664d38bb9c12d06a65f111

# block kernel 28
# arguments: ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1522_local#2939 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#2942 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_0446223af6ad4c6d98374aa79714e564(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v26 = 1:v18
            let v27 = v2[v26]
                let v28 = v1[v26]
                    let v29 = v0[v26]
                        if !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf),Inf)
                            v15[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf))),ifelse(Finch.and((v27 >= v16[]),(v27 < v17[])),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 29
# arguments: ##active#1540_use_dense#1573 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_in_dense#1571 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_in_dense#1571, ##active#1540_use_dense#1573, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_775785a8fc9d464f85d162ad9fd5e1a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 30
# arguments: #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1540_in_dense#1571 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1548 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1522_local#3076 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#3079 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1548_local#3082 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_in_dense#1571, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #changed#1548, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_5ce3919ab5bf4011835e2bac2f5acba3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v28 = 1:v20
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v17[]),(v29 < v18[])),v29,Inf)
                    end
                    v19[] |= !isequal(v30,Inf)
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 31
# arguments: ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1522 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1523 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1539 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_in_dense#1571 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1540 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1548 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1522_local#3129 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1523_local#3132 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1548_local#3135 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_bucket#1511_prev#1539, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_in_dense#1571, #G_stored#1589, #G_stored#1598, #active#1540, #bucket#1520, #changed#1548, #delta#1509, #hi#1523, #lo#1522, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_a2bbb6bcdd0a48ac93f63bbe06ab3bea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v28 = 1:v20
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v17[]),(v29 < v18[])),v29,Inf)
                    end
                    v19[] |= !isequal(v30,Inf)
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 32
# arguments: ##active#1540_in_dense#1571 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1540_in_alt#1580 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_dense#1583, ##D_reached#1524_new#1547, ##active#1540_alt#1569, ##active#1540_in_alt#1580, #G_stored#1589, #G_stored#1598, #bucket#1520, #delta#1509, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_178f9a52cff04487a21313df513d3270(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 33
# arguments: ###D_reached#1524_new#1547_in_dense#1583 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1524_new#1547_in_alt#1603 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1524_new#1547_alt#1581, ###D_reached#1524_new#1547_in_alt#1603, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #bucket#1520, #delta#1509, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2a26b1c711fc4b2db5401aa6dd894abc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 34
# arguments: ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1524_new#1547_nnz_count#1584 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1524_new#1547_nnz_count#1584_local#3197 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #bucket#1520, #delta#1509, #start#1510, D, G, ###D_reached#1524_new#1547_nnz_count#1584
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_954bfb2c9b614db4ada90237d675b902(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v18 = 1:v12
            let v19 = v0[v18]
                v9[v18] <<Finch.initwrite(Inf)>>= v19
                v11[] += !isequal(v19,Inf)
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 35
# arguments: #bucket#1520 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1524_new#1547_alt#1581 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1524_new#1547 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1540_alt#1569 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#1521 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1526 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#1520_local#3231 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#1510_local#3234 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#1509_local#3237 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#1521_local#3240 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1524_new#1547_alt#1581, ##D_reached#1524_new#1547, ##active#1540_alt#1569, #G_stored#1589, #G_stored#1598, #bucket#1520, #condition#1526, #delta#1509, #start#1510, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_7b6a2cf336d144a792246b1eddeb92a9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= 0
        v12[] := v0[]
        v13 .= Inf
        v13[] := v2[]
        v14 .= 0.0
        v14[] := v3[]
        v12[] += 1
        v15 .= 0
        for v22 = 1:v16
            let v23 = v1[v22]
                v15[] += Finch.and((v23 >= (v13[] + (v12[] * v14[]))),!isequal(v23,Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v15[] > 0)
        v0 .= 0
        v0[] := v12[]
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

# block kernel 36
# arguments: #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#1512 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#1509_local#1833 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #G_H#1516, #G_L#1513, #delta#1509, #init_arg#1512, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_2dffb83ad81647818dfa6fc966cd360f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= 0.0
        v7[] := v0[]
        v5 .= Inf
        v6 .= Inf
        for v15 = 1:v8
            for v16 = 1:v9
                let v17 = v1[v16,v15]
                    if !isequal(ifelse(!((v7[] <= v17)),v17,Inf),Inf)
                        v5[v16,v15] <<Finch.initwrite(Inf)>>= ifelse(!((v7[] <= v17)),v17,Inf)
                    end
                    if !isequal(ifelse((v7[] <= v17),v17,Inf),Inf)
                        v6[v16,v15] <<Finch.initwrite(Inf)>>= ifelse((v7[] <= v17),v17,Inf)
                    end
                end
            end
        end
        return v6,v5,v0,v2,v3,v4
    end
end)

# block kernel 37
# arguments: #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#1528 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1535 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_reached#1531, #G_H#1516, #G_L#1513, #bucket#1527, #condition#1535, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_99ec889f822641b3943f82510fea84ad(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v2,v6,v8,v3,v4,v5
    end
end)

# block kernel 38
# arguments: #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#3301 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#3304 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#3307 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#1511_prev#1541, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_021f33eca6e64868a0f435d6f181bf48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v12[] := v7[]
        v13 .= 0.0
        v13[] := v8[]
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v9 .= Inf
        v14 .= 0
        v10 .= Inf
        for v23 = 1:v15
            let v24 = v3[v23]
                v9[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v24 >= v12[]),(v24 < v13[])),v24,Inf)
                v14[] += !isequal(ifelse(Finch.and((v24 >= v12[]),(v24 < v13[])),v24,Inf),Inf)
                v10[v23] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v24 >= v12[]),(v24 < v13[])),v24,Inf)
            end
        end
        v7 .= 0.0
        v7[] := v12[]
        v8 .= 0.0
        v8[] := v13[]
        v11 .= 0
        v11[] := v14[]
        return v10,v4,v5,v6,v9,v1,v2,v8,v7,v0,v3,v11
    end
end)

# block kernel 39
# arguments: ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1558 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #changed#1558, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_783c631b3f524c66a9b075b07e6f392c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v2,v3,v4,v5,v6,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 40
# arguments: ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#1558 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##active#1542_alt#1604, ##active#1542_in_dense#1606, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #changed#1558, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f437da61a9f244b5881ac20d8c825f1b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v2,v14,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 41
# arguments: ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#1558 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##active#1542_alt#1604, ##active#1542_in_dense#1606, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #changed#1558, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4eb479c9db48427b967184406d12e391(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v16,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 42
# arguments: ##active#1542_stored#1622 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_size#1623 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_size#1621 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_est#1625 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_use_dense#1620 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1620, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bf5714d6254f4e3c8b0bfcf78970a38d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v20[] := (v19[] > (0.04 * v3[]))
        return v4,v20,v5,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 43
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_nnz_count#1619 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1531_new#1557_nnz_count#1619_local#3561 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1557_alt#1616, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ###D_reached#1531_new#1557_nnz_count#1619
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_8025f4771d6947f298a20a92a202da32(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v15 .= Inf
        for v29 = 1:v18
            let v30 = v0[v29]
                if !isequal(v30,Inf)
                    for v31 = 1:v20
                        v15[v31] <<min>>= (v30 + v1[v31,v29])
                    end
                end
            end
        end
        v17 .= 0
        for v32 = 1:v20
            v17[] += !isequal(v15[v32],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v2,v3,v15,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ###D_reached#1531_new#1557_stored#1626 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_size#1627 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_use_dense#1620 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_to_sparse#1628 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_to_sparse#1628, ###D_reached#1531_new#1557_use_dense#1620, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9248fec8d3ba4d1d95c7819e8b2703dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v19,v18,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 45
# arguments: ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_use_dense#1620 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1620, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_0ee5b2bc79b94ee2a17d63c94c7602c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v28 = 1:v17
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    v16[v28] <<Finch.initwrite(Inf)>>= v29
                end
            end
        end
        return v16,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1557_use_dense#1620 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1620, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_863d8a8036424516bcf8cc2f611d7b0b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= Inf
        for v28 = 1:v17
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    for v30 = 1:v19
                        let v31 = v1[v30,v28]
                            if !isequal((v29 + v31),Inf)
                                v16[v30] <<min>>= (v29 + v31)
                            end
                        end
                    end
                end
            end
        end
        return v16,v2,v3,v4,v5,v6,v7,v8,v9,v1,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ###D_reached#1531_new#1557_use_dense#1620 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b9bb0f4801624d3ebca50d3c94100275(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: ###active#1542_alt#1604_stored#1631 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_size#1632 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_size#1630 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_est#1634 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_use_dense#1629 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1629, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1cc2ce48ba934a0fa09a199f4d142ae5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v20[] := (v19[] > (0.04 * v3[]))
        return v4,v20,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 49
# arguments: ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_nnz_count#1619 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1531_new#1557_nnz_count#1619_local#3856 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1557_alt#1616, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ###D_reached#1531_new#1557_nnz_count#1619
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_86e5a2224deb46a8b3df263ea9ec9b84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v15 .= Inf
        for v29 = 1:v18
            let v30 = v0[v29]
                if !isequal(v30,Inf)
                    for v31 = 1:v20
                        v15[v31] <<min>>= (v30 + v1[v31,v29])
                    end
                end
            end
        end
        v17 .= 0
        for v32 = 1:v20
            v17[] += !isequal(v15[v32],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v2,v3,v15,v4,v5,v0,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 50
# arguments: ###D_reached#1531_new#1557_stored#1635 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_size#1636 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_use_dense#1629 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_to_sparse#1637 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_to_sparse#1637, ###D_reached#1531_new#1557_use_dense#1629, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_9248fec8d3ba4d1d95c7819e8b2703dc

# block kernel 51
# arguments: ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_use_dense#1629 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1629, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_0ee5b2bc79b94ee2a17d63c94c7602c2

# block kernel 52
# arguments: ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1557_use_dense#1629 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_use_dense#1629, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1009d4861f51467090247b0ca8ecb8f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v16 .= Inf
        for v28 = 1:v17
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    for v30 = 1:v19
                        let v31 = v1[v30,v28]
                            if !isequal((v29 + v31),Inf)
                                v16[v30] <<min>>= (v29 + v31)
                            end
                        end
                    end
                end
            end
        end
        return v16,v2,v3,v4,v5,v6,v0,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: ###D_reached#1531_new#1557_use_dense#1629 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_b9bb0f4801624d3ebca50d3c94100275

# block kernel 54
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_f7906527df0a443693d575a661ae6ace(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v28 = 1:v17
            v0[v28] <<min>>= v1[v28]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 55
# arguments: ###D_reached#1531_new#1557_stored#1610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1609 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_est#1611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc3694859db14a29b6df8bd119af447f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(v0[],v1[])
        v20[] := (v19[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 56
# arguments: ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#4292 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4295 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#4298 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_2fc66647157b49a1aec5e26e93104807(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v16 .= Inf
        v20 .= 0
        for v32 = 1:v21
            let v33 = v2[v32]
                let v34 = v1[v32]
                    let v35 = v0[v32]
                        v16[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v35,Inf),!isequal(v34,ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf))),ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf),Inf)
                        v20[] += !isequal(ifelse(Finch.and(!isequal(v35,Inf),!isequal(v34,ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf))),ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf),Inf),Inf)
                    end
                end
            end
        end
        v17 .= 0
        v17[] := v20[]
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v12,v16,v13,v14,v4,v3,v15,v2,v17
    end
end)

# block kernel 57
# arguments: ##active#1542_stored#1612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1613 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_to_sparse#1614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_to_sparse#1614, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_05bee93e638242f4a8027c7293e28d97(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := (v0[] > (0.04 * v1[]))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v2,v3,v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 58
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
    Finch.@finch_kernel function kernel_b68f72cfd60e410cb1e744386d6eb640(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= Inf
        for v29 = 1:v18
            let v30 = v0[v29]
                if !isequal(v30,Inf)
                    v17[v29] <<Finch.initwrite(Inf)>>= v30
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v17,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 59
# arguments: ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#4349 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4352 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = 1
    Finch.@finch_kernel function kernel_f2912fb3eb7a4f81b0592b354aa7c09c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v17 .= Inf
        for v31 = 1:v20
            let v32 = v2[v31]
                let v33 = v1[v31]
                    let v34 = v0[v31]
                        if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf))),ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf),Inf),Inf)
                            v17[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf))),ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v4,v3,v16,v2
    end
end)

# block kernel 60
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_e7d4c387b3c64a8e8f2ad3640599eb7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v28 = 1:v17
            v0[v28] <<min>>= v1[v28]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 61
# arguments: ###D_reached#1531_new#1557_stored#1610 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1609 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_est#1611 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_bc3694859db14a29b6df8bd119af447f

# block kernel 62
# arguments: ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#4557 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4560 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#4563 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_affd33d2e097484795655a7ff198f397(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v16 .= Inf
        v20 .= 0
        for v32 = 1:v21
            let v33 = v2[v32]
                let v34 = v1[v32]
                    let v35 = v0[v32]
                        v16[v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v35,Inf),!isequal(v34,ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf))),ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf),Inf)
                        v20[] += !isequal(ifelse(Finch.and(!isequal(v35,Inf),!isequal(v34,ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf))),ifelse(Finch.and((v33 >= v18[]),(v33 < v19[])),v33,Inf),Inf),Inf)
                    end
                end
            end
        end
        v17 .= 0
        v17[] := v20[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v12,v16,v13,v14,v4,v3,v15,v2,v17
    end
end)

# block kernel 63
# arguments: ##active#1542_stored#1612 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1613 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_to_sparse#1614 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_to_sparse#1614, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_05bee93e638242f4a8027c7293e28d97

# block kernel 64
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_b68f72cfd60e410cb1e744386d6eb640

# block kernel 65
# arguments: ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#4614 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4617 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = 1
    Finch.@finch_kernel function kernel_a17ed795a2964206a64c2fa5505de2cf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= 0.0
        v18[] := v3[]
        v19 .= 0.0
        v19[] := v4[]
        v17 .= Inf
        for v31 = 1:v20
            let v32 = v2[v31]
                let v33 = v1[v31]
                    let v34 = v0[v31]
                        if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf))),ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf),Inf),Inf)
                            v17[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf))),ifelse(Finch.and((v32 >= v18[]),(v32 < v19[])),v32,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v17,v9,v10,v11,v12,v13,v14,v15,v4,v3,v16,v2
    end
end)

# block kernel 66
# arguments: ##active#1542_use_dense#1608 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_in_dense#1606, ##active#1542_use_dense#1608, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3595e7b038f34920a296250316a0a7d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v18,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 67
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1558 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1529_local#4772 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4775 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1558_local#4778 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_in_dense#1606, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #changed#1558, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_6655f6d8b69b46c9ace5bd6113b1b530(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v19[] := v2[]
        v20 .= 0.0
        v20[] := v3[]
        v21 .= false
        for v33 = 1:v22
            let v34 = v1[v33]
                let v35 = v0[v33]
                    if !isequal(v35,Inf)
                        v4[v33] := ifelse(Finch.and((v34 >= v19[]),(v34 < v20[])),v34,Inf)
                    end
                    v21[] |= !isequal(v35,Inf)
                end
            end
        end
        v18 .= false
        v18[] := v21[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v14,v0,v15,v18,v16,v3,v2,v17,v1
    end
end)

# block kernel 68
# arguments: ##active#1542_alt#1604 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_alt#1616 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#1531_new#1557 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1624 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1633 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1558 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1529_local#4832 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4835 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1558_local#4838 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1531_new#1557_alt#1616, ###D_reached#1531_new#1557_in_dense#1618, ##D_bucket#1511_prev#1541, ##D_reached#1531_new#1557, ##G_L#1513_stored#1624, ##G_L#1513_stored#1633, ##active#1542_alt#1604, ##active#1542_in_dense#1606, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1542, #bucket#1527, #changed#1558, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_095995cb49664807bfd5bef67b85c1a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v19[] := v2[]
        v20 .= 0.0
        v20[] := v3[]
        v21 .= false
        for v33 = 1:v22
            let v34 = v1[v33]
                let v35 = v0[v33]
                    if !isequal(v35,Inf)
                        v4[v33] := ifelse(Finch.and((v34 >= v19[]),(v34 < v20[])),v34,Inf)
                    end
                    v21[] |= !isequal(v35,Inf)
                end
            end
        end
        v18 .= false
        v18[] := v21[]
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v18,v16,v3,v2,v17,v1
    end
end)

# block kernel 69
# arguments: ##active#1542_in_dense#1606 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_alt#1615 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_in_dense#1618, ##active#1542_in_alt#1615, #D_reached#1531, #G_H#1516, #G_L#1513, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b91020394f864890ad4fe273a7b73dd3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 70
# arguments: ###D_reached#1531_new#1557_in_dense#1618 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1557_in_alt#1638 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1557_in_alt#1638, #D_reached#1531, #G_H#1516, #G_L#1513, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e8eb1e43c86c47bf849ef05da393f052(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v10,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 71
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#4897 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#4900 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#1511, #D_reached#1531, #G_H#1516, #G_L#1513, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = 1
    Finch.@finch_kernel function kernel_f86c712351b447cf984da3217750ab0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v9 .= Inf
        for v19 = 1:v12
            let v20 = v0[v19]
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v20 >= v10[]),(v20 < v11[])),v20,Inf)
            end
        end
        return v9,v3,v4,v5,v6,v7,v8,v0
    end
end)

# block kernel 72
# arguments: #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#1562 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#1511_prev#1543, #D_bucket#1511, #D_reached#1531, #G_H#1516, #G_L#1513, #bucket#1527, #delta#1509, #init_arg#1562, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_99d66005243e4a698844093878c981c9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v18 = 1:v10
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        return v9,v0,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 73
# arguments: #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#1531 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#1562 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#1533 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#1528 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1535 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#1527_local#4974 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#1510_local#4977 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#1509_local#4980 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#1528_local#4983 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#1511_prev#1543, #D_reached#1531, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #condition#1535, #delta#1509, #init_arg#1562, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_9d8f1c95f29d4c8ab079674e7a509bdd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v14 .= 0
        v14[] := v3[]
        v15 .= Inf
        v15[] := v4[]
        v16 .= 0.0
        v16[] := v5[]
        v11 .= Inf
        for v28 = 1:v18
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    for v30 = 1:v20
                        let v31 = v1[v30,v28]
                            if !isequal((v29 + v31),Inf)
                                v11[v30] <<min>>= (v29 + v31)
                            end
                        end
                    end
                end
            end
        end
        for v32 = 1:v20
            v2[v32] <<min>>= v11[v32]
        end
        v14[] += 1
        v17 .= 0
        for v33 = 1:v20
            let v34 = v2[v33]
                v17[] += Finch.and((v34 >= (v15[] + (v14[] * v16[]))),!isequal(v34,Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v3 .= 0
        v3[] := v14[]
        return v6,v7,v1,v8,v9,v3,v13,v5,v10,v4,v2
    end
end)

# block kernel 74
# arguments: ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1535 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##active#1544_alt#1673, ##active#1544_in_dense#1675, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #condition#1535, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9cfff9e4335544e1bd12581cbd7f264c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v2,v12,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 75
# arguments: #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_in_dense#1641 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#5081 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#5084 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#5087 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_in_dense#1641, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #changed#1553, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{0.0, Float64}(0.0)
        v24 = Finch.Scalar{0, Int64}(0)
        v25 = 1
    Finch.@finch_kernel function kernel_2c8a64c2993b4d7cacadad947e68a34b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v22 .= 0.0
        v22[] := v14[]
        v23 .= 0.0
        v23[] := v15[]
        v22[] := (v0[] + (v1[] * v2[]))
        v23[] := (v0[] + ((v1[] + 1) * v2[]))
        v16 .= Inf
        v24 .= 0
        v17 .= Inf
        for v38 = 1:v25
            let v39 = v3[v38]
                v16[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v39 >= v22[]),(v39 < v23[])),v39,Inf)
                v24[] += !isequal(ifelse(Finch.and((v39 >= v22[]),(v39 < v23[])),v39,Inf),Inf)
                v17[v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v39 >= v22[]),(v39 < v23[])),v39,Inf)
            end
        end
        v18[] := true
        v19[] := true
        v20[] := true
        v14 .= 0.0
        v14[] := v22[]
        v15 .= 0.0
        v15[] := v23[]
        v21 .= 0
        v21[] := v24[]
        return v4,v20,v17,v5,v6,v7,v8,v9,v19,v10,v11,v12,v16,v13,v1,v18,v2,v15,v14,v0,v3,v21
    end
end)

# block kernel 76
# arguments: ##active#1542_stored#1656 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_size#1657 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_size#1655 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_est#1659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_use_dense#1654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1654, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b9060459ab8e44d3b6073c2e022186eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v22[] := (v21[] > (0.04 * v3[]))
        return v4,v22,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 77
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_nnz_count#1653 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1531_new#1552_nnz_count#1653_local#5259 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ###D_reached#1531_new#1552_nnz_count#1653
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_aa2ebeb2b73243e5b73fe5ddf3aef0ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= Inf
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,Inf)
                    for v35 = 1:v22
                        v17[v35] <<min>>= (v34 + v1[v35,v33])
                    end
                end
            end
        end
        v19 .= 0
        for v36 = 1:v22
            v19[] += !isequal(v17[v36],Inf)
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v17,v5,v6,v7,v8,v9,v1,v0,v10,v11,v12,v13,v14,v15,v16,v18
    end
end)

# block kernel 78
# arguments: ###D_reached#1531_new#1552_stored#1660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_size#1661 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_use_dense#1654 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_to_sparse#1662 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_to_sparse#1662, ###D_reached#1531_new#1552_use_dense#1654, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4a2f44efffe14653b7413d9993e13313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := (v0[] > (0.04 * v1[]))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v2,v21,v20,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 79
# arguments: ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_use_dense#1654 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1654, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
    Finch.@finch_kernel function kernel_744e8eec4ba247189ae7b4b2a4629187(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= Inf
        for v32 = 1:v19
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    v18[v32] <<Finch.initwrite(Inf)>>= v33
                end
            end
        end
        return v18,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 80
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_use_dense#1654 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1654, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_acb4a8c900004f6a8da127eb74a2f398(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= Inf
        for v32 = 1:v19
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    for v34 = 1:v21
                        let v35 = v1[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v18[v34] <<min>>= (v33 + v35)
                            end
                        end
                    end
                end
            end
        end
        return v18,v2,v3,v4,v5,v6,v7,v8,v9,v10,v1,v0,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 81
# arguments: ###D_reached#1531_new#1552_use_dense#1654 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2c6251d3c9e64a04b87c1d3e2653ff69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= v0[]
        return v1,v19,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 82
# arguments: ###active#1542_alt#1639_stored#1665 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_size#1666 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_size#1664 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_est#1668 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_use_dense#1663 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1663, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9247de2286204afeb5a95ff5aa796371(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v22[] := (v21[] > (0.04 * v3[]))
        return v4,v22,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 83
# arguments: ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_nnz_count#1653 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1531_new#1552_nnz_count#1653_local#5590 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ###D_reached#1531_new#1552_nnz_count#1653
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_bd77021be5114de6b98c9f21e0f84ee8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v17 .= Inf
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,Inf)
                    for v35 = 1:v22
                        v17[v35] <<min>>= (v34 + v1[v35,v33])
                    end
                end
            end
        end
        v19 .= 0
        for v36 = 1:v22
            v19[] += !isequal(v17[v36],Inf)
        end
        v18 .= 0
        v18[] := v19[]
        return v2,v3,v4,v17,v5,v6,v0,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v18
    end
end)

# block kernel 84
# arguments: ###D_reached#1531_new#1552_stored#1669 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_size#1670 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_use_dense#1663 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_to_sparse#1671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_to_sparse#1671, ###D_reached#1531_new#1552_use_dense#1663, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_4a2f44efffe14653b7413d9993e13313

# block kernel 85
# arguments: ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_use_dense#1663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1663, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_744e8eec4ba247189ae7b4b2a4629187

# block kernel 86
# arguments: ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_use_dense#1663 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_use_dense#1663, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b1dd4c89e4a347a59c81b1bf2419554f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v18 .= Inf
        for v32 = 1:v19
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    for v34 = 1:v21
                        let v35 = v1[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v18[v34] <<min>>= (v33 + v35)
                            end
                        end
                    end
                end
            end
        end
        return v18,v2,v3,v4,v5,v6,v7,v0,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 87
# arguments: ###D_reached#1531_new#1552_use_dense#1663 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_2c6251d3c9e64a04b87c1d3e2653ff69

# block kernel 88
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_4cf78486dcd4476883f725364458f694(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            v0[v32] <<min>>= v1[v32]
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0
    end
end)

# block kernel 89
# arguments: ###D_reached#1531_new#1552_stored#1644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1643 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_est#1645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4bf53cac6890456ab1311211a534f1c5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := min(v0[],v1[])
        v22[] := (v21[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v9,v22,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 90
# arguments: ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#6080 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6083 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#6086 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_3ae4acab35ef40e3b185a072a06a67e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v18 .= Inf
        v22 .= 0
        for v36 = 1:v23
            let v37 = v2[v36]
                let v38 = v1[v36]
                    let v39 = v0[v36]
                        v18[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf))),ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf),Inf)
                        v22[] += !isequal(ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf))),ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf),Inf),Inf)
                    end
                end
            end
        end
        v19 .= 0
        v19[] := v22[]
        return v5,v6,v1,v7,v0,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v4,v3,v17,v2,v19
    end
end)

# block kernel 91
# arguments: ##active#1542_stored#1646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1647 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_to_sparse#1648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_to_sparse#1648, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_724cc76a4d1d414c8c4ff414e784781b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21[] := (v0[] > (0.04 * v1[]))
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= !(v21[])
        return v2,v3,v4,v5,v6,v7,v8,v9,v22,v21,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 92
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = 1
    Finch.@finch_kernel function kernel_725059e1a44e4459b5f4c48040b35f59(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19 .= Inf
        for v33 = 1:v20
            let v34 = v0[v33]
                if !isequal(v34,Inf)
                    v19[v33] <<Finch.initwrite(Inf)>>= v34
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v19,v8,v9,v10,v11,v0,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 93
# arguments: ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#6143 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6146 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
    Finch.@finch_kernel function kernel_ecb1e45dacd94e1693c7dbd67b65d53c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v19 .= Inf
        for v35 = 1:v22
            let v36 = v2[v35]
                let v37 = v1[v35]
                    let v38 = v0[v35]
                        if !isequal(ifelse(Finch.and(!isequal(v38,Inf),!isequal(v37,ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf))),ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf),Inf),Inf)
                            v19[v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v38,Inf),!isequal(v37,ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf))),ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v7,v0,v8,v9,v19,v10,v11,v12,v13,v14,v15,v16,v17,v4,v3,v18,v2
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = 1
    Finch.@finch_kernel function kernel_7457c2336b984f949c362fc91a32cfd4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        for v32 = 1:v19
            v0[v32] <<min>>= v1[v32]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v0
    end
end)

# block kernel 95
# arguments: ###D_reached#1531_new#1552_stored#1644 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1643 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_est#1645 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_4bf53cac6890456ab1311211a534f1c5

# block kernel 96
# arguments: ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_nnz_count#1607 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#1529_local#6375 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6378 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#1542_nnz_count#1607_local#6381 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ##active#1542_nnz_count#1607
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_16ec8e8dce9b484fa475be4da3b719ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v18 .= Inf
        v22 .= 0
        for v36 = 1:v23
            let v37 = v2[v36]
                let v38 = v1[v36]
                    let v39 = v0[v36]
                        v18[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf))),ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf),Inf)
                        v22[] += !isequal(ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf))),ifelse(Finch.and((v37 >= v20[]),(v37 < v21[])),v37,Inf),Inf),Inf)
                    end
                end
            end
        end
        v19 .= 0
        v19[] := v22[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v4,v3,v17,v2,v19
    end
end)

# block kernel 97
# arguments: ##active#1542_stored#1646 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_size#1647 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1542_to_sparse#1648 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_to_sparse#1648, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_724cc76a4d1d414c8c4ff414e784781b

# block kernel 98
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
# reuses kernel_725059e1a44e4459b5f4c48040b35f59

# block kernel 99
# arguments: ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#6438 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6441 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
    Finch.@finch_kernel function kernel_ebd946396cc24eab85f2ff09e27479eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] := v3[]
        v21 .= 0.0
        v21[] := v4[]
        v19 .= Inf
        for v35 = 1:v22
            let v36 = v2[v35]
                let v37 = v1[v35]
                    let v38 = v0[v35]
                        if !isequal(ifelse(Finch.and(!isequal(v38,Inf),!isequal(v37,ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf))),ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf),Inf),Inf)
                            v19[v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v38,Inf),!isequal(v37,ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf))),ifelse(Finch.and((v36 >= v20[]),(v36 < v21[])),v36,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v19,v10,v11,v12,v13,v14,v15,v16,v17,v4,v3,v18,v2
    end
end)

# block kernel 100
# arguments: ##active#1542_use_dense#1642 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1641 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_in_dense#1641, ##active#1542_use_dense#1642, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b44775cb49bb4749aac46d00352076a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v8,v20,v0,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 101
# arguments: #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_dense#1641 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1529_local#6614 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6617 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1553_local#6620 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_in_dense#1641, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #changed#1553, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
    Finch.@finch_kernel function kernel_80c9e3c2431648a393898e45a1e23505(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= 0.0
        v21[] := v2[]
        v22 .= 0.0
        v22[] := v3[]
        v23 .= false
        for v37 = 1:v24
            let v38 = v1[v37]
                let v39 = v0[v37]
                    if !isequal(v39,Inf)
                        v4[v37] := ifelse(Finch.and((v38 >= v21[]),(v38 < v22[])),v38,Inf)
                    end
                    v23[] |= !isequal(v39,Inf)
                end
            end
        end
        v20 .= false
        v20[] := v23[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0,v16,v17,v20,v18,v3,v2,v19,v1
    end
end)

# block kernel 102
# arguments: ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#1511_prev#1541 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_in_dense#1641 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1542 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#1553 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#1529_local#6680 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6683 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#1553_local#6686 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1541, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_in_dense#1641, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1542, #active#1544, #bucket#1527, #changed#1553, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0.0, Float64}(0.0)
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
    Finch.@finch_kernel function kernel_00fa23051a644a0991173ff5bb815b56(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v21 .= 0.0
        v21[] := v2[]
        v22 .= 0.0
        v22[] := v3[]
        v23 .= false
        for v37 = 1:v24
            let v38 = v1[v37]
                let v39 = v0[v37]
                    if !isequal(v39,Inf)
                        v4[v37] := ifelse(Finch.and((v38 >= v21[]),(v38 < v22[])),v38,Inf)
                    end
                    v23[] |= !isequal(v39,Inf)
                end
            end
        end
        v20 .= false
        v20[] := v23[]
        return v5,v6,v4,v7,v8,v9,v10,v0,v11,v12,v13,v14,v15,v16,v17,v20,v18,v3,v2,v19,v1
    end
end)

# block kernel 103
# arguments: ##active#1542_in_dense#1641 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1542_in_alt#1649 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_dense#1652, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1542_in_alt#1649, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c39ae49576044c04917220b98abe2898(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v7,v18,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 104
# arguments: ###D_reached#1531_new#1552_in_dense#1652 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_in_alt#1672 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ###D_reached#1531_new#1552_in_alt#1672, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2430f9208bbe4cda8bfce12922ec002b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v17,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 105
# arguments: ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_nnz_count#1653 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#1531_new#1552_nnz_count#1653_local#6782 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #hi#1530, #lo#1529, #start#1510, D, ###D_reached#1531_new#1552_nnz_count#1653
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_329e1627898d48d4a37230000ed5022a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v17 .= 0
        for v29 = 1:v18
            let v30 = v0[v29]
                v15[v29] <<Finch.initwrite(Inf)>>= v30
                v17[] += !isequal(v30,Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v0,v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 106
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#1529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#1530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#1529_local#6832 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#1530_local#6835 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
    Finch.@finch_kernel function kernel_131108e746ab4b71bbfd0d2788fb0656(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v16 .= Inf
        for v31 = 1:v19
            let v32 = v0[v31]
                v16[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v32 >= v17[]),(v32 < v18[])),v32,Inf)
            end
        end
        return v3,v4,v5,v6,v7,v8,v9,v16,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 107
# arguments: ##D_bucket#1511_stored#1679 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1544_size#1678 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_est#1680 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1544_use_dense#1677 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_use_dense#1677, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c9d5d2461af49279614d40312e580cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v18,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 108
# arguments: ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_nnz_count#1676 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#1544_nnz_count#1676_local#6933 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D, ##active#1544_nnz_count#1676
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_87adcfea5e5c4cbc94bf12bec8250232(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v16 .= 0
        for v29 = 1:v17
            let v30 = v1[v29]
                let v31 = v0[v29]
                    v14[v29] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v31,v30),v30,Inf)
                    v16[] += !isequal(ifelse(!isequal(v31,v30),v30,Inf),Inf)
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v0,v3,v4,v5,v6,v7,v1,v8,v9,v14,v10,v11,v12,v13,v15
    end
end)

# block kernel 109
# arguments: ##active#1544_stored#1681 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1544_size#1682 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_use_dense#1677 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1544_to_sparse#1683 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_to_sparse#1683, ##active#1544_use_dense#1677, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d2f9c0d1cf844320bc0f12740b69fecf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v7,v8,v18,v17,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 110
# arguments: #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_use_dense#1677 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_use_dense#1677, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_5a49b8a22992434d9ab0a79b545792ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            let v29 = v0[v28]
                if !isequal(v29,Inf)
                    v15[v28] <<Finch.initwrite(Inf)>>= v29
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v0,v11,v12,v13,v14
    end
end)

# block kernel 111
# arguments: ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_use_dense#1677 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_use_dense#1677, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_a474da5faac54d2dbb7d3e60c54396e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v28 = 1:v16
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(ifelse(!isequal(v30,v29),v29,Inf),Inf)
                        v15[v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v30,v29),v29,Inf)
                    end
                end
            end
        end
        return v2,v0,v3,v4,v5,v6,v15,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 112
# arguments: ##active#1544_use_dense#1677 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_in_dense#1675, ##active#1544_use_dense#1677, #D_bucket#1511, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_91b0208d77a24e149f3e8893d8c26477(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v16,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 113
# arguments: #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#1533 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_in_dense#1675, #D_reached_heavy#1533, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_e41427b5b9534d0ca6ce34c9c20f8bce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        v16 .= Inf
        for v30 = 1:v17
            let v31 = v0[v30]
                if !isequal(v31,Inf)
                    v2[v30] := v1[v30]
                end
                if !isequal(v31,Inf)
                    for v32 = 1:v21
                        let v33 = v3[v32,v30]
                            if !isequal((v31 + v33),Inf)
                                v16[v32] <<min>>= (v31 + v33)
                            end
                        end
                    end
                end
            end
        end
        return v4,v2,v5,v6,v7,v8,v9,v10,v16,v3,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 114
# arguments: ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#1511 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#1533 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_in_dense#1675, #D_reached_heavy#1533, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a2ffeccc77be4431b03f618615c23fae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        v16 .= Inf
        for v30 = 1:v17
            let v31 = v0[v30]
                if !isequal(v31,Inf)
                    v2[v30] := v1[v30]
                end
                if !isequal(v31,Inf)
                    for v32 = 1:v21
                        let v33 = v3[v32,v30]
                            if !isequal((v31 + v33),Inf)
                                v16[v32] <<min>>= (v31 + v33)
                            end
                        end
                    end
                end
            end
        end
        return v4,v2,v5,v6,v7,v8,v0,v9,v16,v3,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 115
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#1533 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#1527 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#1510 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#1509 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#1531_new#1552_alt#1650 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#1511_prev#1543 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#1531_new#1552 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#1513_stored#1658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#1513_stored#1667 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1542_alt#1639 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_alt#1673 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#1516 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#1513 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1544 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#1528 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#1535 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#1527_local#7272 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#1510_local#7275 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#1509_local#7278 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#1528_local#7281 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#1531_new#1552_alt#1650, ##D_bucket#1511_prev#1543, ##D_reached#1531_new#1552, ##G_L#1513_stored#1658, ##G_L#1513_stored#1667, ##active#1542_alt#1639, ##active#1544_alt#1673, ##active#1544_in_dense#1675, #G_H#1516, #G_L#1513, #active#1544, #bucket#1527, #condition#1535, #delta#1509, #start#1510, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{Inf, Float64}(Inf)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_9a95dc62d604497ea864034b5822685e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0
        v18[] := v2[]
        v19 .= Inf
        v19[] := v3[]
        v20 .= 0.0
        v20[] := v4[]
        for v34 = 1:v22
            v0[v34] <<min>>= v1[v34]
        end
        v18[] += 1
        v21 .= 0
        for v35 = 1:v22
            let v36 = v0[v35]
                v21[] += Finch.and((v36 >= (v19[] + (v18[] * v20[]))),!isequal(v36,Inf))
            end
        end
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= (v21[] > 0)
        v2 .= 0
        v2[] := v18[]
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v2,v17,v4,v3,v0
    end
end)

# block kernel 116
# arguments: ##active#1544_in_dense#1675 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1544_in_alt#1684 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#1544_in_alt#1684, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_019300dc61a5462185d7dd001d854613(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 117
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1546_nnz_count#1688 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#1546_nnz_count#1688_local#1777 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#1545, #active#1546, D, D_new, G, ##active#1546_nnz_count#1688
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_34f8d5f5018149598ca8a6e39fef42c7(v0,v1,v2,v3,v4,v5,v6,v7)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                v3[v13] <<Finch.initwrite(Inf)>>= v14
                v6[] += !isequal(v14,Inf)
                v4[v13] <<Finch.initwrite(Inf)>>= v14
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v4,v3,v0,v1,v2,v5
    end
end)

# block kernel 118
# arguments: #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1565 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#1564, #D_prev#1545, #active#1546, #changed#1565, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3652763defe04b03badb6c9f640fcbc0(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

# block kernel 119
# arguments: ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1565 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#1546_alt#1685, ##active#1546_in_dense#1687, #D_new_new#1564, #D_prev#1545, #active#1546, #changed#1565, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7562b79703d4f54b1f65c821a7976f9(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 120
# arguments: ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#1565 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_in_dense#1687, #D_new_new#1564, #D_prev#1545, #active#1546, #changed#1565, D, G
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
    Finch.@finch_kernel function kernel_cfca4ae8c380483db2b50f0b8887fb65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 121
# arguments: ##active#1546_stored#1704 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#1705 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_size#1703 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_est#1707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_use_dense#1702 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1702, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_01d939cdf8ae42fba759132ea9f5f663(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

# block kernel 122
# arguments: #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_nnz_count#1701 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#1564_nnz_count#1701_local#7429 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#1564_alt#1698, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G, ##D_new_new#1564_nnz_count#1701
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
    Finch.@finch_kernel function kernel_5bf6c868ad034d8ca7940baa3f1d5a71(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 123
# arguments: ##D_new_new#1564_stored#1708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_size#1709 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_use_dense#1702 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_to_sparse#1710 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_to_sparse#1710, ##D_new_new#1564_use_dense#1702, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_f713248a2b9e4ff3874ffe356af809fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 124
# arguments: #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_use_dense#1702 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1702, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_4c703edbe613460d9f2dd9fc23230bb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

# block kernel 125
# arguments: #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_use_dense#1702 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1702, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_185bf6f9d31a4a948dcd5ea0dfb08446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 126
# arguments: ##D_new_new#1564_use_dense#1702 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_0342e9598e244eda873ddf36aec3fd8d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 127
# arguments: ###active#1546_alt#1685_stored#1713 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#1714 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_size#1712 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_est#1716 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_use_dense#1711 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1711, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_0a85e3ab54664d809a2379ec7e34a75e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

# block kernel 128
# arguments: ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_nnz_count#1701 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#1564_nnz_count#1701_local#7622 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#1564_alt#1698, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G, ##D_new_new#1564_nnz_count#1701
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
    Finch.@finch_kernel function kernel_769cfd3f3d2d468eaec26e9c391e3b22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

# block kernel 129
# arguments: ##D_new_new#1564_stored#1717 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_size#1718 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_use_dense#1711 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_to_sparse#1719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_to_sparse#1719, ##D_new_new#1564_use_dense#1711, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_f713248a2b9e4ff3874ffe356af809fd

# block kernel 130
# arguments: #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_use_dense#1711 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1711, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_4c703edbe613460d9f2dd9fc23230bb6

# block kernel 131
# arguments: ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_use_dense#1711 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_use_dense#1711, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_c36944b4f01540b09e9fb936f56e60bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

# block kernel 132
# arguments: ##D_new_new#1564_use_dense#1711 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_0342e9598e244eda873ddf36aec3fd8d

# block kernel 133
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_98c1c0a186754caf82ce919ea5124358(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 134
# arguments: #D_stored#1691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_stored#1692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_size#1690 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_est#1693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_2d05dc6146f449f18f6df111a41adfb1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 135
# arguments: #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1546_nnz_count#1688 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#1546_nnz_count#1688_local#7907 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G, ##active#1546_nnz_count#1688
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
    Finch.@finch_kernel function kernel_f5396cf261a04ebbabe83bdbcbe6eb74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 136
# arguments: ##active#1546_stored#1694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_size#1695 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_to_sparse#1696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_to_sparse#1696, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_633cb5c20b1e4288aaf91d0bd5548e9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 137
# arguments: #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_4aa91365af1c45099485940e823ae087(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 138
# arguments: #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_6d0658465330410b816fa87dd4a85e58(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 139
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_c9cd447cc4dc4eaa88f15421ab111d98(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

# block kernel 140
# arguments: #D_stored#1691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#1564_stored#1692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_size#1690 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_est#1693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_2d05dc6146f449f18f6df111a41adfb1

# block kernel 141
# arguments: ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1546_nnz_count#1688 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#1546_nnz_count#1688_local#8077 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G, ##active#1546_nnz_count#1688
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
    Finch.@finch_kernel function kernel_a9418ad21fa44d579ad90341186f4714(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 142
# arguments: ##active#1546_stored#1694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#1546_size#1695 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_to_sparse#1696 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_to_sparse#1696, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_633cb5c20b1e4288aaf91d0bd5548e9a

# block kernel 143
# arguments: #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
# reuses kernel_4aa91365af1c45099485940e823ae087

# block kernel 144
# arguments: ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_883147898699487587976d0e66ad3761(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 145
# arguments: ##active#1546_use_dense#1689 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_in_dense#1687, ##active#1546_use_dense#1689, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, D, G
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
    Finch.@finch_kernel function kernel_395fb923a3e34231a8daff734b1d6515(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 146
# arguments: #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#1565_local#8212 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_in_dense#1687, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, #changed#1565, D, G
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
    Finch.@finch_kernel function kernel_7a5c951ccdad44778e3ef696a6094dc4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 147
# arguments: ##active#1546_alt#1685 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#1545 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_alt#1698 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#1564 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#1706 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#1715 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#1546 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#1565 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#1565_local#8249 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#1564_alt#1698, ##D_new_new#1564_in_dense#1700, ##active#1546_alt#1685, ##active#1546_in_dense#1687, #D_new_new#1564, #D_prev#1545, #G_stored#1706, #G_stored#1715, #active#1546, #changed#1565, D, G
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
    Finch.@finch_kernel function kernel_fd59e8be1d704a48b6f83df814211741(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 148
# arguments: ##active#1546_in_dense#1687 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#1546_in_alt#1697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_in_dense#1700, ##active#1546_in_alt#1697, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e83fb34c71644a07810550b26916deab(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 149
# arguments: ##D_new_new#1564_in_dense#1700 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#1564_in_alt#1720 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#1564_in_alt#1720, D
# reuses kernel_019300dc61a5462185d7dd001d854613

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6(1)))
glam_alloc_7(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function sssp(G, source)
    local nG0, D, D_new, _ok_1537, _condition_1538, __ok_1537_local_1739, _delta_1509, _start_1510, __start_1510_local_1754, _init_arg_1512, _D_bucket_1511, _ok_1519, _condition_1536, __delta_1509_local_1802, __ok_1519_local_1805, _D_reached_1524, _bucket_1520, _remaining_1521, _condition_1526, _init_arg_1549, _active_1540, __active_1540_nnz_count_1572, _init_arg_1551, __D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, _init_arg_1570, __active_1540_alt_1569, _init_arg_1582, ___D_reached_1524_new_1547_alt_1581, _G_stored_1589, _G_stored_1598, _lo_1522, _hi_1523, __D_bucket_1511_prev_1539, _changed_1548, __active_1540_in_dense_1571, ___D_reached_1524_new_1547_in_dense_1583, __lo_1522_local_1905, __hi_1523_local_1908, ___active_1540_nnz_count_1572_local_1911, ___D_reached_1524_new_1547_size_1586, __active_1540_stored_1587, _G_size_1588, ___D_reached_1524_new_1547_est_1590, ___D_reached_1524_new_1547_use_dense_1585, ____D_reached_1524_new_1547_nnz_count_1584_local_2033, ___D_reached_1524_new_1547_stored_1591, ___D_reached_1524_new_1547_size_1592, ___D_reached_1524_new_1547_to_sparse_1593, ___D_reached_1524_new_1547_size_1595, ___active_1540_alt_1569_stored_1596, _G_size_1597, ___D_reached_1524_new_1547_est_1599, ___D_reached_1524_new_1547_use_dense_1594, ____D_reached_1524_new_1547_nnz_count_1584_local_2286, ___D_reached_1524_new_1547_stored_1600, ___D_reached_1524_new_1547_size_1601, ___D_reached_1524_new_1547_to_sparse_1602, __active_1540_size_1574, ___D_reached_1524_new_1547_stored_1575, __active_1540_est_1576, __active_1540_use_dense_1573, __lo_1522_local_2659, __hi_1523_local_2662, ___active_1540_nnz_count_1572_local_2665, __active_1540_stored_1577, __active_1540_size_1578, __active_1540_to_sparse_1579, __lo_1522_local_2709, __hi_1523_local_2712, __lo_1522_local_2889, __hi_1523_local_2892, ___active_1540_nnz_count_1572_local_2895, __lo_1522_local_2939, __hi_1523_local_2942, __lo_1522_local_3076, __hi_1523_local_3079, __changed_1548_local_3082, __lo_1522_local_3129, __hi_1523_local_3132, __changed_1548_local_3135, __active_1540_in_alt_1580, ___D_reached_1524_new_1547_in_alt_1603, ____D_reached_1524_new_1547_nnz_count_1584_local_3197, __bucket_1520_local_3231, __start_1510_local_3234, __delta_1509_local_3237, __remaining_1521_local_3240, _G_L_1513, _G_H_1516, __delta_1509_local_1833, _D_reached_1531, _bucket_1527, _remaining_1528, _condition_1535, _lo_1529, _hi_1530, _active_1542, __D_bucket_1511_prev_1541, __active_1542_nnz_count_1607, __lo_1529_local_3301, __hi_1530_local_3304, ___active_1542_nnz_count_1607_local_3307, _init_arg_1561, __D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, _changed_1558, _init_arg_1605, __active_1542_alt_1604, __active_1542_in_dense_1606, _init_arg_1617, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __G_L_1513_stored_1624, __G_L_1513_stored_1633, ___D_reached_1531_new_1557_size_1621, __active_1542_stored_1622, __G_L_1513_size_1623, ___D_reached_1531_new_1557_est_1625, ___D_reached_1531_new_1557_use_dense_1620, ____D_reached_1531_new_1557_nnz_count_1619_local_3561, ___D_reached_1531_new_1557_stored_1626, ___D_reached_1531_new_1557_size_1627, ___D_reached_1531_new_1557_to_sparse_1628, ___D_reached_1531_new_1557_size_1630, ___active_1542_alt_1604_stored_1631, __G_L_1513_size_1632, ___D_reached_1531_new_1557_est_1634, ___D_reached_1531_new_1557_use_dense_1629, ____D_reached_1531_new_1557_nnz_count_1619_local_3856, ___D_reached_1531_new_1557_stored_1635, ___D_reached_1531_new_1557_size_1636, ___D_reached_1531_new_1557_to_sparse_1637, __active_1542_size_1609, ___D_reached_1531_new_1557_stored_1610, __active_1542_est_1611, __active_1542_use_dense_1608, __lo_1529_local_4292, __hi_1530_local_4295, ___active_1542_nnz_count_1607_local_4298, __active_1542_stored_1612, __active_1542_size_1613, __active_1542_to_sparse_1614, __lo_1529_local_4349, __hi_1530_local_4352, __lo_1529_local_4557, __hi_1530_local_4560, ___active_1542_nnz_count_1607_local_4563, __lo_1529_local_4614, __hi_1530_local_4617, __lo_1529_local_4772, __hi_1530_local_4775, __changed_1558_local_4778, __lo_1529_local_4832, __hi_1530_local_4835, __changed_1558_local_4838, __active_1542_in_alt_1615, ___D_reached_1531_new_1557_in_alt_1638, __lo_1529_local_4897, __hi_1530_local_4900, _init_arg_1562, __D_bucket_1511_prev_1543, _active_1544, __active_1544_nnz_count_1676, _D_reached_heavy_1533, __bucket_1527_local_4974, __start_1510_local_4977, __delta_1509_local_4980, __remaining_1528_local_4983, _init_arg_1556, __D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, _init_arg_1674, __active_1544_alt_1673, __active_1544_in_dense_1675, _init_arg_1640, __active_1542_alt_1639, _init_arg_1651, ___D_reached_1531_new_1552_alt_1650, __G_L_1513_stored_1658, __G_L_1513_stored_1667, _changed_1553, __active_1542_in_dense_1641, ___D_reached_1531_new_1552_in_dense_1652, __lo_1529_local_5081, __hi_1530_local_5084, ___active_1542_nnz_count_1607_local_5087, ___D_reached_1531_new_1552_size_1655, __active_1542_stored_1656, __G_L_1513_size_1657, ___D_reached_1531_new_1552_est_1659, ___D_reached_1531_new_1552_use_dense_1654, ____D_reached_1531_new_1552_nnz_count_1653_local_5259, ___D_reached_1531_new_1552_stored_1660, ___D_reached_1531_new_1552_size_1661, ___D_reached_1531_new_1552_to_sparse_1662, ___D_reached_1531_new_1552_size_1664, ___active_1542_alt_1639_stored_1665, __G_L_1513_size_1666, ___D_reached_1531_new_1552_est_1668, ___D_reached_1531_new_1552_use_dense_1663, ____D_reached_1531_new_1552_nnz_count_1653_local_5590, ___D_reached_1531_new_1552_stored_1669, ___D_reached_1531_new_1552_size_1670, ___D_reached_1531_new_1552_to_sparse_1671, __active_1542_size_1643, ___D_reached_1531_new_1552_stored_1644, __active_1542_est_1645, __active_1542_use_dense_1642, __lo_1529_local_6080, __hi_1530_local_6083, ___active_1542_nnz_count_1607_local_6086, __active_1542_stored_1646, __active_1542_size_1647, __active_1542_to_sparse_1648, __lo_1529_local_6143, __hi_1530_local_6146, __lo_1529_local_6375, __hi_1530_local_6378, ___active_1542_nnz_count_1607_local_6381, __lo_1529_local_6438, __hi_1530_local_6441, __lo_1529_local_6614, __hi_1530_local_6617, __changed_1553_local_6620, __lo_1529_local_6680, __hi_1530_local_6683, __changed_1553_local_6686, __active_1542_in_alt_1649, ___D_reached_1531_new_1552_in_alt_1672, ____D_reached_1531_new_1552_nnz_count_1653_local_6782, __lo_1529_local_6832, __hi_1530_local_6835, __active_1544_size_1678, __D_bucket_1511_stored_1679, __active_1544_est_1680, __active_1544_use_dense_1677, ___active_1544_nnz_count_1676_local_6933, __active_1544_stored_1681, __active_1544_size_1682, __active_1544_to_sparse_1683, __bucket_1527_local_7272, __start_1510_local_7275, __delta_1509_local_7278, __remaining_1528_local_7281, __active_1544_in_alt_1684, _active_1546, _D_prev_1545, __active_1546_nnz_count_1688, ___active_1546_nnz_count_1688_local_1777, _init_arg_1568, _D_new_new_1564, __D_new_new_1564_nnz_count_1701, _changed_1565, _init_arg_1686, __active_1546_alt_1685, __active_1546_in_dense_1687, _init_arg_1699, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, _G_stored_1706, _G_stored_1715, __D_new_new_1564_size_1703, __active_1546_stored_1704, _G_size_1705, __D_new_new_1564_est_1707, __D_new_new_1564_use_dense_1702, ___D_new_new_1564_nnz_count_1701_local_7429, __D_new_new_1564_stored_1708, __D_new_new_1564_size_1709, __D_new_new_1564_to_sparse_1710, __D_new_new_1564_size_1712, ___active_1546_alt_1685_stored_1713, _G_size_1714, __D_new_new_1564_est_1716, __D_new_new_1564_use_dense_1711, ___D_new_new_1564_nnz_count_1701_local_7622, __D_new_new_1564_stored_1717, __D_new_new_1564_size_1718, __D_new_new_1564_to_sparse_1719, __active_1546_size_1690, _D_stored_1691, __D_new_new_1564_stored_1692, __active_1546_est_1693, __active_1546_use_dense_1689, ___active_1546_nnz_count_1688_local_7907, __active_1546_stored_1694, __active_1546_size_1695, __active_1546_to_sparse_1696, ___active_1546_nnz_count_1688_local_8077, __changed_1565_local_8212, __changed_1565_local_8249, __active_1546_in_alt_1697, __D_new_new_1564_in_alt_1720
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_1537 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_1538 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_1537_local_1739 = Finch.Scalar{true, Bool}(true)
    (_condition_1538, D, D_new, G, ) = kernel_c57364ad8e564797ac629f05da37c67f(D, source, G, D_new, _ok_1537, _condition_1538, __ok_1537_local_1739, finch_size(G, 0), finch_size(G, 1))
    __ok_1537_local_1739 = glam_release!(__ok_1537_local_1739, glam_args)
    _ok_1537 = glam_release!(_ok_1537, glam_args)
    if _condition_1538[]
        _condition_1538 = glam_release!(_condition_1538, glam_args)
        _delta_1509 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_1510 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_1510_local_1754 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_1509, _start_1510, D, G, ) = kernel_b815e65e4886435cab01857cd3f1169e(D, G, _delta_1509, _start_1510, __start_1510_local_1754, finch_size(D, 0))
        __start_1510_local_1754 = glam_release!(__start_1510_local_1754, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_1512 = glam_size(D, 0)
        _D_bucket_1511 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1512[]))), Int(_init_arg_1512[])))
        _ok_1519 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_1536 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_1509_local_1802 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_1519_local_1805 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_1511, _condition_1536, _delta_1509, _init_arg_1512, _start_1510, D, G, ) = kernel_def2a59f383e47048762e7d0c5ae8370(G, _delta_1509, _D_bucket_1511, _init_arg_1512, _start_1510, D, _ok_1519, _condition_1536, __delta_1509_local_1802, __ok_1519_local_1805, finch_size(G, 0), finch_size(G, 1))
        __delta_1509_local_1802 = glam_release!(__delta_1509_local_1802, glam_args)
        __ok_1519_local_1805 = glam_release!(__ok_1519_local_1805, glam_args)
        _ok_1519 = glam_release!(_ok_1519, glam_args)
        if _condition_1536[]
            _condition_1536 = glam_release!(_condition_1536, glam_args)
            _D_reached_1524 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1512[]))), Int(_init_arg_1512[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1512[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1512 = glam_release!(_init_arg_1512, glam_args)
            _bucket_1520 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_1521 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_1526 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_1511, _D_reached_1524, _bucket_1520, _condition_1526, _delta_1509, _start_1510, D, G, ) = kernel_90f86bc413d147ecb9e37e0bf334efc7(_D_bucket_1511, _D_reached_1524, _delta_1509, _start_1510, D, G, _bucket_1520, _remaining_1521, _condition_1526)
            _remaining_1521 = glam_release!(_remaining_1521, glam_args)
            _init_arg_1549 = glam_size(_D_bucket_1511, 0)
            _D_bucket_1511 = glam_release!(_D_bucket_1511, glam_args)
            _active_1540 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1549[]))), Int(_init_arg_1549[])))
            _init_arg_1549 = glam_release!(_init_arg_1549, glam_args)
            __active_1540_nnz_count_1572 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_1540_nnz_count_1572 = glam_release!(__active_1540_nnz_count_1572, glam_args)
            _init_arg_1551 = glam_size(_D_reached_1524, 0)
            _D_reached_1524 = glam_release!(_D_reached_1524, glam_args)
            __D_reached_1524_new_1547 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1551[]))), Int(_init_arg_1551[])))
            _init_arg_1551 = glam_release!(_init_arg_1551, glam_args)
            ___D_reached_1524_new_1547_nnz_count_1584 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_1570 = glam_size(_active_1540, 0)
            _active_1540 = glam_release!(_active_1540, glam_args)
            __active_1540_alt_1569 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1570[]))), Int(_init_arg_1570[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1570[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1570 = glam_release!(_init_arg_1570, glam_args)
            _init_arg_1582 = glam_size(__D_reached_1524_new_1547, 0)
            ___D_reached_1524_new_1547_alt_1581 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1582[]))), Int(_init_arg_1582[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1582[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1582 = glam_release!(_init_arg_1582, glam_args)
            _G_stored_1589 = glam_dimension_size(G, 1)
            _G_stored_1598 = glam_dimension_size(G, 1)
            while _condition_1526[]
                _condition_1526 = glam_release!(_condition_1526, glam_args)
                _lo_1522 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_1523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_1540 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_1511_prev_1539 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_1548 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_1540_in_dense_1571 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_1524_new_1547_in_dense_1583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_1540_nnz_count_1572 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __lo_1522_local_1905 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_1523_local_1908 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_1540_nnz_count_1572_local_1911 = Finch.Scalar{0, Int64}(0)
                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_dense_1571, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _changed_1548, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_nnz_count_1572, ) = kernel_0218d32816f04304803027d08ba47ea2(_start_1510, _bucket_1520, _delta_1509, D, ___D_reached_1524_new_1547_alt_1581, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, G, _lo_1522, _hi_1523, _active_1540, __D_bucket_1511_prev_1539, _changed_1548, __active_1540_in_dense_1571, ___D_reached_1524_new_1547_in_dense_1583, __active_1540_nnz_count_1572, __lo_1522_local_1905, __hi_1523_local_1908, ___active_1540_nnz_count_1572_local_1911, finch_size(D, 0))
                ___active_1540_nnz_count_1572_local_1911 = glam_release!(___active_1540_nnz_count_1572_local_1911, glam_args)
                __hi_1523_local_1908 = glam_release!(__hi_1523_local_1908, glam_args)
                __lo_1522_local_1905 = glam_release!(__lo_1522_local_1905, glam_args)
                while _changed_1548[]
                    _changed_1548 = glam_release!(_changed_1548, glam_args)
                    ___D_reached_1524_new_1547_in_dense_1583 = glam_release!(___D_reached_1524_new_1547_in_dense_1583, glam_args)
                    if __active_1540_in_dense_1571[]
                        __active_1540_in_dense_1571 = glam_release!(__active_1540_in_dense_1571, glam_args)
                        ___D_reached_1524_new_1547_size_1586 = glam_size(__D_reached_1524_new_1547, 0)
                        __active_1540_stored_1587 = glam_nnz(_active_1540, __active_1540_nnz_count_1572, 0)
                        _G_size_1588 = glam_size(G, 0)
                        ___D_reached_1524_new_1547_est_1590 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_1524_new_1547_use_dense_1585 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_8808eef29b5d4a4e9ae07359b173e0bd(__active_1540_stored_1587, _G_size_1588, _G_stored_1589, ___D_reached_1524_new_1547_size_1586, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_est_1590, ___D_reached_1524_new_1547_use_dense_1585)
                        ___D_reached_1524_new_1547_est_1590 = glam_release!(___D_reached_1524_new_1547_est_1590, glam_args)
                        ___D_reached_1524_new_1547_size_1586 = glam_release!(___D_reached_1524_new_1547_size_1586, glam_args)
                        __active_1540_stored_1587 = glam_release!(__active_1540_stored_1587, glam_args)
                        _G_size_1588 = glam_release!(_G_size_1588, glam_args)
                        if ___D_reached_1524_new_1547_use_dense_1585[]
                            ___D_reached_1524_new_1547_nnz_count_1584 = glam_release!(___D_reached_1524_new_1547_nnz_count_1584, glam_args)
                            __D_reached_1524_new_1547 = glam_release!(__D_reached_1524_new_1547, glam_args)
                            __D_reached_1524_new_1547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_1524_new_1547_nnz_count_1584 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_1524_new_1547_nnz_count_1584_local_2033 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_nnz_count_1584, ) = kernel_82145befc45d4fa5973f83b09dcada26(_active_1540, G, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, __D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, ____D_reached_1524_new_1547_nnz_count_1584_local_2033, finch_size(_active_1540, 0), finch_size(G, 1))
                            ____D_reached_1524_new_1547_nnz_count_1584_local_2033 = glam_release!(____D_reached_1524_new_1547_nnz_count_1584_local_2033, glam_args)
                            ___D_reached_1524_new_1547_use_dense_1585 = glam_release!(___D_reached_1524_new_1547_use_dense_1585, glam_args)
                            ___D_reached_1524_new_1547_stored_1591 = glam_nnz(__D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, 0)
                            ___D_reached_1524_new_1547_size_1592 = glam_size(__D_reached_1524_new_1547, 0)
                            ___D_reached_1524_new_1547_use_dense_1585 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_1524_new_1547_to_sparse_1593 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_to_sparse_1593, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_b05d578100114c4a9db4753e722cf53c(___D_reached_1524_new_1547_stored_1591, ___D_reached_1524_new_1547_size_1592, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_use_dense_1585, ___D_reached_1524_new_1547_to_sparse_1593)
                            ___D_reached_1524_new_1547_size_1592 = glam_release!(___D_reached_1524_new_1547_size_1592, glam_args)
                            ___D_reached_1524_new_1547_stored_1591 = glam_release!(___D_reached_1524_new_1547_stored_1591, glam_args)
                            if ___D_reached_1524_new_1547_to_sparse_1593[]
                                ___D_reached_1524_new_1547_to_sparse_1593 = glam_release!(___D_reached_1524_new_1547_to_sparse_1593, glam_args)
                                ___D_reached_1524_new_1547_alt_1581 = glam_release!(___D_reached_1524_new_1547_alt_1581, glam_args)
                                ___D_reached_1524_new_1547_alt_1581 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1524_new_1547, 0), ))
                                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_739cbb1c022849abbee0467a9fcb7c1d(__D_reached_1524_new_1547, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_alt_1581, finch_size(__D_reached_1524_new_1547, 0))
                            else
                                ___D_reached_1524_new_1547_to_sparse_1593 = glam_release!(___D_reached_1524_new_1547_to_sparse_1593, glam_args)
                            end
                        else
                            ___D_reached_1524_new_1547_alt_1581 = glam_release!(___D_reached_1524_new_1547_alt_1581, glam_args)
                            ___D_reached_1524_new_1547_alt_1581 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_0b203dfd43b14577acc09946a0903e13(_active_1540, G, ___D_reached_1524_new_1547_use_dense_1585, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, ___D_reached_1524_new_1547_alt_1581, finch_size(_active_1540, 0), finch_size(G, 1))
                        end
                        ___D_reached_1524_new_1547_in_dense_1583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_0c95a4f63bdb430dbc532c13c21c3fd5(___D_reached_1524_new_1547_use_dense_1585, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_in_dense_1583)
                        ___D_reached_1524_new_1547_use_dense_1585 = glam_release!(___D_reached_1524_new_1547_use_dense_1585, glam_args)
                    else
                        __active_1540_in_dense_1571 = glam_release!(__active_1540_in_dense_1571, glam_args)
                        ___D_reached_1524_new_1547_size_1595 = glam_size(__D_reached_1524_new_1547, 0)
                        ___active_1540_alt_1569_stored_1596 = glam_dimension_size(__active_1540_alt_1569, 0)
                        _G_size_1597 = glam_size(G, 0)
                        ___D_reached_1524_new_1547_est_1599 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_1524_new_1547_use_dense_1594 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_d1df369d5a45474e9859faa2cb30a188(___active_1540_alt_1569_stored_1596, _G_size_1597, _G_stored_1598, ___D_reached_1524_new_1547_size_1595, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_est_1599, ___D_reached_1524_new_1547_use_dense_1594)
                        ___D_reached_1524_new_1547_est_1599 = glam_release!(___D_reached_1524_new_1547_est_1599, glam_args)
                        ___D_reached_1524_new_1547_size_1595 = glam_release!(___D_reached_1524_new_1547_size_1595, glam_args)
                        ___active_1540_alt_1569_stored_1596 = glam_release!(___active_1540_alt_1569_stored_1596, glam_args)
                        _G_size_1597 = glam_release!(_G_size_1597, glam_args)
                        if ___D_reached_1524_new_1547_use_dense_1594[]
                            ___D_reached_1524_new_1547_nnz_count_1584 = glam_release!(___D_reached_1524_new_1547_nnz_count_1584, glam_args)
                            __D_reached_1524_new_1547 = glam_release!(__D_reached_1524_new_1547, glam_args)
                            __D_reached_1524_new_1547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_1524_new_1547_nnz_count_1584 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_1524_new_1547_nnz_count_1584_local_2286 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_nnz_count_1584, ) = kernel_97f64efa2a0541faaaa11619c68ed3d6(__active_1540_alt_1569, G, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, __D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, ____D_reached_1524_new_1547_nnz_count_1584_local_2286, finch_size(__active_1540_alt_1569, 0), finch_size(G, 1))
                            ____D_reached_1524_new_1547_nnz_count_1584_local_2286 = glam_release!(____D_reached_1524_new_1547_nnz_count_1584_local_2286, glam_args)
                            ___D_reached_1524_new_1547_use_dense_1594 = glam_release!(___D_reached_1524_new_1547_use_dense_1594, glam_args)
                            ___D_reached_1524_new_1547_stored_1600 = glam_nnz(__D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, 0)
                            ___D_reached_1524_new_1547_size_1601 = glam_size(__D_reached_1524_new_1547, 0)
                            ___D_reached_1524_new_1547_use_dense_1594 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_1524_new_1547_to_sparse_1602 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_to_sparse_1602, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_b05d578100114c4a9db4753e722cf53c(___D_reached_1524_new_1547_stored_1600, ___D_reached_1524_new_1547_size_1601, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_use_dense_1594, ___D_reached_1524_new_1547_to_sparse_1602)
                            ___D_reached_1524_new_1547_size_1601 = glam_release!(___D_reached_1524_new_1547_size_1601, glam_args)
                            ___D_reached_1524_new_1547_stored_1600 = glam_release!(___D_reached_1524_new_1547_stored_1600, glam_args)
                            if ___D_reached_1524_new_1547_to_sparse_1602[]
                                ___D_reached_1524_new_1547_to_sparse_1602 = glam_release!(___D_reached_1524_new_1547_to_sparse_1602, glam_args)
                                ___D_reached_1524_new_1547_alt_1581 = glam_release!(___D_reached_1524_new_1547_alt_1581, glam_args)
                                ___D_reached_1524_new_1547_alt_1581 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1524_new_1547, 0), ))
                                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_739cbb1c022849abbee0467a9fcb7c1d(__D_reached_1524_new_1547, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_alt_1581, finch_size(__D_reached_1524_new_1547, 0))
                            else
                                ___D_reached_1524_new_1547_to_sparse_1602 = glam_release!(___D_reached_1524_new_1547_to_sparse_1602, glam_args)
                            end
                        else
                            ___D_reached_1524_new_1547_alt_1581 = glam_release!(___D_reached_1524_new_1547_alt_1581, glam_args)
                            ___D_reached_1524_new_1547_alt_1581 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_d82a4b897a0749a4980501fc90e8a337(__active_1540_alt_1569, G, ___D_reached_1524_new_1547_use_dense_1594, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, ___D_reached_1524_new_1547_alt_1581, finch_size(__active_1540_alt_1569, 0), finch_size(G, 1))
                        end
                        ___D_reached_1524_new_1547_in_dense_1583 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_0c95a4f63bdb430dbc532c13c21c3fd5(___D_reached_1524_new_1547_use_dense_1594, ___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ___D_reached_1524_new_1547_in_dense_1583)
                        ___D_reached_1524_new_1547_use_dense_1594 = glam_release!(___D_reached_1524_new_1547_use_dense_1594, glam_args)
                    end
                    if ___D_reached_1524_new_1547_in_dense_1583[]
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_a3fd079a92574097ac3c4072fb5bdcc1(D, __D_reached_1524_new_1547, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, G, finch_size(D, 0))
                        __active_1540_size_1574 = glam_size(_active_1540, 0)
                        ___D_reached_1524_new_1547_stored_1575 = glam_nnz(__D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, 0)
                        __active_1540_est_1576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_1540_use_dense_1573 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_f8cb41b5c3ce4ce78f9fd4db22a2fcdf(___D_reached_1524_new_1547_stored_1575, __active_1540_size_1574, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_est_1576, __active_1540_use_dense_1573)
                        ___D_reached_1524_new_1547_stored_1575 = glam_release!(___D_reached_1524_new_1547_stored_1575, glam_args)
                        __active_1540_est_1576 = glam_release!(__active_1540_est_1576, glam_args)
                        __active_1540_size_1574 = glam_release!(__active_1540_size_1574, glam_args)
                        if __active_1540_use_dense_1573[]
                            __active_1540_nnz_count_1572 = glam_release!(__active_1540_nnz_count_1572, glam_args)
                            _active_1540 = glam_release!(_active_1540, glam_args)
                            _active_1540 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_1524_new_1547, 0), ))
                            __active_1540_nnz_count_1572 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_1522_local_2659 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1523_local_2662 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_1540_nnz_count_1572_local_2665 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_nnz_count_1572, ) = kernel_59e92649c17340e0898f484c0fe88e86(__D_reached_1524_new_1547, __D_bucket_1511_prev_1539, D, _lo_1522, _hi_1523, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, G, _active_1540, __active_1540_nnz_count_1572, __lo_1522_local_2659, __hi_1523_local_2662, ___active_1540_nnz_count_1572_local_2665, finch_size(__D_reached_1524_new_1547, 0))
                            ___active_1540_nnz_count_1572_local_2665 = glam_release!(___active_1540_nnz_count_1572_local_2665, glam_args)
                            __active_1540_use_dense_1573 = glam_release!(__active_1540_use_dense_1573, glam_args)
                            __hi_1523_local_2662 = glam_release!(__hi_1523_local_2662, glam_args)
                            __lo_1522_local_2659 = glam_release!(__lo_1522_local_2659, glam_args)
                            __active_1540_stored_1577 = glam_nnz(_active_1540, __active_1540_nnz_count_1572, 0)
                            __active_1540_size_1578 = glam_size(_active_1540, 0)
                            __active_1540_use_dense_1573 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_1540_to_sparse_1579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_to_sparse_1579, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_57de5144190045e882a3914953f3c4de(__active_1540_stored_1577, __active_1540_size_1578, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_use_dense_1573, __active_1540_to_sparse_1579)
                            __active_1540_size_1578 = glam_release!(__active_1540_size_1578, glam_args)
                            __active_1540_stored_1577 = glam_release!(__active_1540_stored_1577, glam_args)
                            if __active_1540_to_sparse_1579[]
                                __active_1540_to_sparse_1579 = glam_release!(__active_1540_to_sparse_1579, glam_args)
                                __active_1540_alt_1569 = glam_release!(__active_1540_alt_1569, glam_args)
                                __active_1540_alt_1569 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1540, 0), ))
                                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_e10ac76e5f664d38bb9c12d06a65f111(_active_1540, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_alt_1569, finch_size(_active_1540, 0))
                            else
                                __active_1540_to_sparse_1579 = glam_release!(__active_1540_to_sparse_1579, glam_args)
                            end
                        else
                            __active_1540_alt_1569 = glam_release!(__active_1540_alt_1569, glam_args)
                            __active_1540_alt_1569 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1524_new_1547, 0), ))
                            __lo_1522_local_2709 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1523_local_2712 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_3fcb849a94fd40409897ce13210981be(__D_reached_1524_new_1547, __D_bucket_1511_prev_1539, D, _lo_1522, _hi_1523, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _start_1510, G, __active_1540_alt_1569, __lo_1522_local_2709, __hi_1523_local_2712, finch_size(__D_reached_1524_new_1547, 0))
                            __hi_1523_local_2712 = glam_release!(__hi_1523_local_2712, glam_args)
                            __lo_1522_local_2709 = glam_release!(__lo_1522_local_2709, glam_args)
                        end
                    else
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_c3cfd31705cc4681950804bb3d138cda(D, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, G, finch_size(D, 0))
                        __active_1540_size_1574 = glam_size(_active_1540, 0)
                        ___D_reached_1524_new_1547_stored_1575 = glam_dimension_size(___D_reached_1524_new_1547_alt_1581, 0)
                        __active_1540_est_1576 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_1540_use_dense_1573 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_f8cb41b5c3ce4ce78f9fd4db22a2fcdf(___D_reached_1524_new_1547_stored_1575, __active_1540_size_1574, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_est_1576, __active_1540_use_dense_1573)
                        ___D_reached_1524_new_1547_stored_1575 = glam_release!(___D_reached_1524_new_1547_stored_1575, glam_args)
                        __active_1540_est_1576 = glam_release!(__active_1540_est_1576, glam_args)
                        __active_1540_size_1574 = glam_release!(__active_1540_size_1574, glam_args)
                        if __active_1540_use_dense_1573[]
                            __active_1540_nnz_count_1572 = glam_release!(__active_1540_nnz_count_1572, glam_args)
                            _active_1540 = glam_release!(_active_1540, glam_args)
                            _active_1540 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1524_new_1547_alt_1581, 0), ))
                            __active_1540_nnz_count_1572 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_1522_local_2889 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1523_local_2892 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_1540_nnz_count_1572_local_2895 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_nnz_count_1572, ) = kernel_9ce7ead9eeb34d508caf3e05acd95e68(___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, D, _lo_1522, _hi_1523, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, G, _active_1540, __active_1540_nnz_count_1572, __lo_1522_local_2889, __hi_1523_local_2892, ___active_1540_nnz_count_1572_local_2895, finch_size(___D_reached_1524_new_1547_alt_1581, 0))
                            ___active_1540_nnz_count_1572_local_2895 = glam_release!(___active_1540_nnz_count_1572_local_2895, glam_args)
                            __active_1540_use_dense_1573 = glam_release!(__active_1540_use_dense_1573, glam_args)
                            __hi_1523_local_2892 = glam_release!(__hi_1523_local_2892, glam_args)
                            __lo_1522_local_2889 = glam_release!(__lo_1522_local_2889, glam_args)
                            __active_1540_stored_1577 = glam_nnz(_active_1540, __active_1540_nnz_count_1572, 0)
                            __active_1540_size_1578 = glam_size(_active_1540, 0)
                            __active_1540_use_dense_1573 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_1540_to_sparse_1579 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_to_sparse_1579, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_57de5144190045e882a3914953f3c4de(__active_1540_stored_1577, __active_1540_size_1578, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_use_dense_1573, __active_1540_to_sparse_1579)
                            __active_1540_size_1578 = glam_release!(__active_1540_size_1578, glam_args)
                            __active_1540_stored_1577 = glam_release!(__active_1540_stored_1577, glam_args)
                            if __active_1540_to_sparse_1579[]
                                __active_1540_to_sparse_1579 = glam_release!(__active_1540_to_sparse_1579, glam_args)
                                __active_1540_alt_1569 = glam_release!(__active_1540_alt_1569, glam_args)
                                __active_1540_alt_1569 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1540, 0), ))
                                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_e10ac76e5f664d38bb9c12d06a65f111(_active_1540, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_alt_1569, finch_size(_active_1540, 0))
                            else
                                __active_1540_to_sparse_1579 = glam_release!(__active_1540_to_sparse_1579, glam_args)
                            end
                        else
                            __active_1540_alt_1569 = glam_release!(__active_1540_alt_1569, glam_args)
                            __active_1540_alt_1569 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1524_new_1547_alt_1581, 0), ))
                            __lo_1522_local_2939 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1523_local_2942 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_0446223af6ad4c6d98374aa79714e564(___D_reached_1524_new_1547_alt_1581, __D_bucket_1511_prev_1539, D, _lo_1522, _hi_1523, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _start_1510, G, __active_1540_alt_1569, __lo_1522_local_2939, __hi_1523_local_2942, finch_size(___D_reached_1524_new_1547_alt_1581, 0))
                            __hi_1523_local_2942 = glam_release!(__hi_1523_local_2942, glam_args)
                            __lo_1522_local_2939 = glam_release!(__lo_1522_local_2939, glam_args)
                        end
                    end
                    __active_1540_in_dense_1571 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_dense_1571, __active_1540_use_dense_1573, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_775785a8fc9d464f85d162ad9fd5e1a4(__active_1540_use_dense_1573, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, __active_1540_in_dense_1571)
                    if __active_1540_use_dense_1573[]
                        __active_1540_use_dense_1573 = glam_release!(__active_1540_use_dense_1573, glam_args)
                        _changed_1548 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_1522_local_3076 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_1523_local_3079 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_1548_local_3082 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_dense_1571, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _changed_1548, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_5ce3919ab5bf4011835e2bac2f5acba3(_active_1540, D, _lo_1522, _hi_1523, __D_bucket_1511_prev_1539, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_dense_1571, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, G, _changed_1548, __lo_1522_local_3076, __hi_1523_local_3079, __changed_1548_local_3082, finch_size(_active_1540, 0))
                        __changed_1548_local_3082 = glam_release!(__changed_1548_local_3082, glam_args)
                        __hi_1523_local_3079 = glam_release!(__hi_1523_local_3079, glam_args)
                        __lo_1522_local_3076 = glam_release!(__lo_1522_local_3076, glam_args)
                    else
                        __active_1540_use_dense_1573 = glam_release!(__active_1540_use_dense_1573, glam_args)
                        _changed_1548 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_1522_local_3129 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_1523_local_3132 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_1548_local_3135 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_bucket_1511_prev_1539, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_dense_1571, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _changed_1548, _delta_1509, _hi_1523, _lo_1522, _start_1510, D, G, ) = kernel_a2bbb6bcdd0a48ac93f63bbe06ab3bea(__active_1540_alt_1569, D, _lo_1522, _hi_1523, __D_bucket_1511_prev_1539, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_in_dense_1571, _G_stored_1589, _G_stored_1598, _active_1540, _bucket_1520, _delta_1509, _start_1510, G, _changed_1548, __lo_1522_local_3129, __hi_1523_local_3132, __changed_1548_local_3135, finch_size(__active_1540_alt_1569, 0))
                        __changed_1548_local_3135 = glam_release!(__changed_1548_local_3135, glam_args)
                        __hi_1523_local_3132 = glam_release!(__hi_1523_local_3132, glam_args)
                        __lo_1522_local_3129 = glam_release!(__lo_1522_local_3129, glam_args)
                    end
                end
                _changed_1548 = glam_release!(_changed_1548, glam_args)
                __active_1540_in_alt_1580 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_alt_1569, __active_1540_in_alt_1580, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, ) = kernel_178f9a52cff04487a21313df513d3270(__active_1540_in_dense_1571, ___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_dense_1583, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, __active_1540_in_alt_1580)
                __D_bucket_1511_prev_1539 = glam_release!(__D_bucket_1511_prev_1539, glam_args)
                __active_1540_in_dense_1571 = glam_release!(__active_1540_in_dense_1571, glam_args)
                __active_1540_nnz_count_1572 = glam_release!(__active_1540_nnz_count_1572, glam_args)
                _active_1540 = glam_release!(_active_1540, glam_args)
                _hi_1523 = glam_release!(_hi_1523, glam_args)
                _lo_1522 = glam_release!(_lo_1522, glam_args)
                if __active_1540_in_alt_1580[]
                    __active_1540_in_alt_1580 = glam_release!(__active_1540_in_alt_1580, glam_args)
                else
                    __active_1540_in_alt_1580 = glam_release!(__active_1540_in_alt_1580, glam_args)
                end
                ___D_reached_1524_new_1547_in_alt_1603 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_1524_new_1547_alt_1581, ___D_reached_1524_new_1547_in_alt_1603, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, ) = kernel_2a26b1c711fc4b2db5401aa6dd894abc(___D_reached_1524_new_1547_in_dense_1583, ___D_reached_1524_new_1547_alt_1581, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, ___D_reached_1524_new_1547_in_alt_1603)
                ___D_reached_1524_new_1547_in_dense_1583 = glam_release!(___D_reached_1524_new_1547_in_dense_1583, glam_args)
                if ___D_reached_1524_new_1547_in_alt_1603[]
                    ___D_reached_1524_new_1547_in_alt_1603 = glam_release!(___D_reached_1524_new_1547_in_alt_1603, glam_args)
                    ___D_reached_1524_new_1547_nnz_count_1584 = glam_release!(___D_reached_1524_new_1547_nnz_count_1584, glam_args)
                    __D_reached_1524_new_1547 = glam_release!(__D_reached_1524_new_1547, glam_args)
                    __D_reached_1524_new_1547 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1524_new_1547_alt_1581, 0), ))
                    ___D_reached_1524_new_1547_nnz_count_1584 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ____D_reached_1524_new_1547_nnz_count_1584_local_3197 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_1524_new_1547_alt_1581, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, ___D_reached_1524_new_1547_nnz_count_1584, ) = kernel_954bfb2c9b614db4ada90237d675b902(___D_reached_1524_new_1547_alt_1581, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _delta_1509, _start_1510, D, G, __D_reached_1524_new_1547, ___D_reached_1524_new_1547_nnz_count_1584, ____D_reached_1524_new_1547_nnz_count_1584_local_3197, finch_size(___D_reached_1524_new_1547_alt_1581, 0))
                    ____D_reached_1524_new_1547_nnz_count_1584_local_3197 = glam_release!(____D_reached_1524_new_1547_nnz_count_1584_local_3197, glam_args)
                else
                    ___D_reached_1524_new_1547_in_alt_1603 = glam_release!(___D_reached_1524_new_1547_in_alt_1603, glam_args)
                end
                _remaining_1521 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_1526 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_1520_local_3231 = Finch.Scalar{0, Int64}(0)
                __start_1510_local_3234 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_1509_local_3237 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_1521_local_3240 = Finch.Scalar{0, Int64}(0)
                (___D_reached_1524_new_1547_alt_1581, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, _bucket_1520, _condition_1526, _delta_1509, _start_1510, D, G, ) = kernel_7b6a2cf336d144a792246b1eddeb92a9(_bucket_1520, D, _start_1510, _delta_1509, ___D_reached_1524_new_1547_alt_1581, __D_reached_1524_new_1547, __active_1540_alt_1569, _G_stored_1589, _G_stored_1598, G, _remaining_1521, _condition_1526, __bucket_1520_local_3231, __start_1510_local_3234, __delta_1509_local_3237, __remaining_1521_local_3240, finch_size(D, 0))
                __bucket_1520_local_3231 = glam_release!(__bucket_1520_local_3231, glam_args)
                __delta_1509_local_3237 = glam_release!(__delta_1509_local_3237, glam_args)
                __remaining_1521_local_3240 = glam_release!(__remaining_1521_local_3240, glam_args)
                __start_1510_local_3234 = glam_release!(__start_1510_local_3234, glam_args)
                _remaining_1521 = glam_release!(_remaining_1521, glam_args)
            end
            _condition_1526 = glam_release!(_condition_1526, glam_args)
            ___D_reached_1524_new_1547_alt_1581 = glam_release!(___D_reached_1524_new_1547_alt_1581, glam_args)
            ___D_reached_1524_new_1547_nnz_count_1584 = glam_release!(___D_reached_1524_new_1547_nnz_count_1584, glam_args)
            __D_reached_1524_new_1547 = glam_release!(__D_reached_1524_new_1547, glam_args)
            __active_1540_alt_1569 = glam_release!(__active_1540_alt_1569, glam_args)
            _G_stored_1589 = glam_release!(_G_stored_1589, glam_args)
            _G_stored_1598 = glam_release!(_G_stored_1598, glam_args)
            _bucket_1520 = glam_release!(_bucket_1520, glam_args)
            _delta_1509 = glam_release!(_delta_1509, glam_args)
            _start_1510 = glam_release!(_start_1510, glam_args)
        else
            _condition_1536 = glam_release!(_condition_1536, glam_args)
            _G_L_1513 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_1516 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_1509_local_1833 = Finch.Scalar{0.0, Float64}(0.0)
            (_G_H_1516, _G_L_1513, _delta_1509, _init_arg_1512, _start_1510, D, ) = kernel_2dffb83ad81647818dfa6fc966cd360f(_delta_1509, G, _init_arg_1512, _start_1510, D, _G_L_1513, _G_H_1516, __delta_1509_local_1833, finch_size(G, 0), finch_size(G, 1))
            __delta_1509_local_1833 = glam_release!(__delta_1509_local_1833, glam_args)
            _D_bucket_1511 = glam_release!(_D_bucket_1511, glam_args)
            _D_reached_1531 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1512[]))), Int(_init_arg_1512[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1512[])), Finch.PlusOneVector(Int64[])))
            _init_arg_1512 = glam_release!(_init_arg_1512, glam_args)
            _bucket_1527 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_1528 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_1535 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _condition_1535, _delta_1509, _start_1510, D, ) = kernel_99ec889f822641b3943f82510fea84ad(_D_reached_1531, _G_H_1516, _G_L_1513, _delta_1509, _start_1510, D, _bucket_1527, _remaining_1528, _condition_1535)
            _remaining_1528 = glam_release!(_remaining_1528, glam_args)
            while _condition_1535[]
                _condition_1535 = glam_release!(_condition_1535, glam_args)
                _lo_1529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_1530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_1511_prev_1541 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __lo_1529_local_3301 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_1530_local_3304 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_1542_nnz_count_1607_local_3307 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_1511_prev_1541, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_021f33eca6e64868a0f435d6f181bf48(_start_1510, _bucket_1527, _delta_1509, D, _D_reached_1531, _G_H_1516, _G_L_1513, _lo_1529, _hi_1530, _active_1542, __D_bucket_1511_prev_1541, __active_1542_nnz_count_1607, __lo_1529_local_3301, __hi_1530_local_3304, ___active_1542_nnz_count_1607_local_3307, finch_size(D, 0))
                ___active_1542_nnz_count_1607_local_3307 = glam_release!(___active_1542_nnz_count_1607_local_3307, glam_args)
                __hi_1530_local_3304 = glam_release!(__hi_1530_local_3304, glam_args)
                __lo_1529_local_3301 = glam_release!(__lo_1529_local_3301, glam_args)
                _init_arg_1561 = glam_size(_D_reached_1531, 0)
                __D_reached_1531_new_1557 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1561[]))), Int(_init_arg_1561[])))
                _init_arg_1561 = glam_release!(_init_arg_1561, glam_args)
                ___D_reached_1531_new_1557_nnz_count_1619 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                _changed_1558 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_1511_prev_1541, __D_reached_1531_new_1557, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_783c631b3f524c66a9b075b07e6f392c(__D_bucket_1511_prev_1541, __D_reached_1531_new_1557, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, _changed_1558)
                _init_arg_1605 = glam_size(_active_1542, 0)
                __active_1542_alt_1604 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1605[]))), Int(_init_arg_1605[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1605[])), Finch.PlusOneVector(Int64[])))
                _init_arg_1605 = glam_release!(_init_arg_1605, glam_args)
                __active_1542_in_dense_1606 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_f437da61a9f244b5881ac20d8c825f1b(__D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_in_dense_1606)
                _init_arg_1617 = glam_size(__D_reached_1531_new_1557, 0)
                ___D_reached_1531_new_1557_alt_1616 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1617[]))), Int(_init_arg_1617[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1617[])), Finch.PlusOneVector(Int64[])))
                _init_arg_1617 = glam_release!(_init_arg_1617, glam_args)
                ___D_reached_1531_new_1557_in_dense_1618 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4eb479c9db48427b967184406d12e391(___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_in_dense_1618)
                __G_L_1513_stored_1624 = glam_dimension_size(_G_L_1513, 1)
                __G_L_1513_stored_1633 = glam_dimension_size(_G_L_1513, 1)
                while _changed_1558[]
                    _changed_1558 = glam_release!(_changed_1558, glam_args)
                    ___D_reached_1531_new_1557_in_dense_1618 = glam_release!(___D_reached_1531_new_1557_in_dense_1618, glam_args)
                    if __active_1542_in_dense_1606[]
                        __active_1542_in_dense_1606 = glam_release!(__active_1542_in_dense_1606, glam_args)
                        ___D_reached_1531_new_1557_size_1621 = glam_size(__D_reached_1531_new_1557, 0)
                        __active_1542_stored_1622 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                        __G_L_1513_size_1623 = glam_size(_G_L_1513, 0)
                        ___D_reached_1531_new_1557_est_1625 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_1531_new_1557_use_dense_1620 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_bf5714d6254f4e3c8b0bfcf78970a38d(__active_1542_stored_1622, __G_L_1513_size_1623, __G_L_1513_stored_1624, ___D_reached_1531_new_1557_size_1621, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_est_1625, ___D_reached_1531_new_1557_use_dense_1620)
                        ___D_reached_1531_new_1557_est_1625 = glam_release!(___D_reached_1531_new_1557_est_1625, glam_args)
                        ___D_reached_1531_new_1557_size_1621 = glam_release!(___D_reached_1531_new_1557_size_1621, glam_args)
                        __G_L_1513_size_1623 = glam_release!(__G_L_1513_size_1623, glam_args)
                        __active_1542_stored_1622 = glam_release!(__active_1542_stored_1622, glam_args)
                        if ___D_reached_1531_new_1557_use_dense_1620[]
                            ___D_reached_1531_new_1557_nnz_count_1619 = glam_release!(___D_reached_1531_new_1557_nnz_count_1619, glam_args)
                            __D_reached_1531_new_1557 = glam_release!(__D_reached_1531_new_1557, glam_args)
                            __D_reached_1531_new_1557 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1513, 1), ))
                            ___D_reached_1531_new_1557_nnz_count_1619 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_1531_new_1557_nnz_count_1619_local_3561 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_nnz_count_1619, ) = kernel_8025f4771d6947f298a20a92a202da32(_active_1542, _G_L_1513, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, ____D_reached_1531_new_1557_nnz_count_1619_local_3561, finch_size(_active_1542, 0), finch_size(_G_L_1513, 1))
                            ____D_reached_1531_new_1557_nnz_count_1619_local_3561 = glam_release!(____D_reached_1531_new_1557_nnz_count_1619_local_3561, glam_args)
                            ___D_reached_1531_new_1557_use_dense_1620 = glam_release!(___D_reached_1531_new_1557_use_dense_1620, glam_args)
                            ___D_reached_1531_new_1557_stored_1626 = glam_nnz(__D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, 0)
                            ___D_reached_1531_new_1557_size_1627 = glam_size(__D_reached_1531_new_1557, 0)
                            ___D_reached_1531_new_1557_use_dense_1620 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_1531_new_1557_to_sparse_1628 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_to_sparse_1628, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_9248fec8d3ba4d1d95c7819e8b2703dc(___D_reached_1531_new_1557_stored_1626, ___D_reached_1531_new_1557_size_1627, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_use_dense_1620, ___D_reached_1531_new_1557_to_sparse_1628)
                            ___D_reached_1531_new_1557_size_1627 = glam_release!(___D_reached_1531_new_1557_size_1627, glam_args)
                            ___D_reached_1531_new_1557_stored_1626 = glam_release!(___D_reached_1531_new_1557_stored_1626, glam_args)
                            if ___D_reached_1531_new_1557_to_sparse_1628[]
                                ___D_reached_1531_new_1557_to_sparse_1628 = glam_release!(___D_reached_1531_new_1557_to_sparse_1628, glam_args)
                                ___D_reached_1531_new_1557_alt_1616 = glam_release!(___D_reached_1531_new_1557_alt_1616, glam_args)
                                ___D_reached_1531_new_1557_alt_1616 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1557, 0), ))
                                (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_0ee5b2bc79b94ee2a17d63c94c7602c2(__D_reached_1531_new_1557, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_alt_1616, finch_size(__D_reached_1531_new_1557, 0))
                            else
                                ___D_reached_1531_new_1557_to_sparse_1628 = glam_release!(___D_reached_1531_new_1557_to_sparse_1628, glam_args)
                            end
                        else
                            ___D_reached_1531_new_1557_alt_1616 = glam_release!(___D_reached_1531_new_1557_alt_1616, glam_args)
                            ___D_reached_1531_new_1557_alt_1616 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1513, 1), ))
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_863d8a8036424516bcf8cc2f611d7b0b(_active_1542, _G_L_1513, ___D_reached_1531_new_1557_use_dense_1620, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_alt_1616, finch_size(_active_1542, 0), finch_size(_G_L_1513, 1))
                        end
                        ___D_reached_1531_new_1557_in_dense_1618 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b9bb0f4801624d3ebca50d3c94100275(___D_reached_1531_new_1557_use_dense_1620, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_in_dense_1618)
                        ___D_reached_1531_new_1557_use_dense_1620 = glam_release!(___D_reached_1531_new_1557_use_dense_1620, glam_args)
                    else
                        __active_1542_in_dense_1606 = glam_release!(__active_1542_in_dense_1606, glam_args)
                        ___D_reached_1531_new_1557_size_1630 = glam_size(__D_reached_1531_new_1557, 0)
                        ___active_1542_alt_1604_stored_1631 = glam_dimension_size(__active_1542_alt_1604, 0)
                        __G_L_1513_size_1632 = glam_size(_G_L_1513, 0)
                        ___D_reached_1531_new_1557_est_1634 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_1531_new_1557_use_dense_1629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_1cc2ce48ba934a0fa09a199f4d142ae5(___active_1542_alt_1604_stored_1631, __G_L_1513_size_1632, __G_L_1513_stored_1633, ___D_reached_1531_new_1557_size_1630, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_est_1634, ___D_reached_1531_new_1557_use_dense_1629)
                        ___D_reached_1531_new_1557_est_1634 = glam_release!(___D_reached_1531_new_1557_est_1634, glam_args)
                        ___D_reached_1531_new_1557_size_1630 = glam_release!(___D_reached_1531_new_1557_size_1630, glam_args)
                        ___active_1542_alt_1604_stored_1631 = glam_release!(___active_1542_alt_1604_stored_1631, glam_args)
                        __G_L_1513_size_1632 = glam_release!(__G_L_1513_size_1632, glam_args)
                        if ___D_reached_1531_new_1557_use_dense_1629[]
                            ___D_reached_1531_new_1557_nnz_count_1619 = glam_release!(___D_reached_1531_new_1557_nnz_count_1619, glam_args)
                            __D_reached_1531_new_1557 = glam_release!(__D_reached_1531_new_1557, glam_args)
                            __D_reached_1531_new_1557 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1513, 1), ))
                            ___D_reached_1531_new_1557_nnz_count_1619 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ____D_reached_1531_new_1557_nnz_count_1619_local_3856 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_nnz_count_1619, ) = kernel_86e5a2224deb46a8b3df263ea9ec9b84(__active_1542_alt_1604, _G_L_1513, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __G_L_1513_stored_1624, __G_L_1513_stored_1633, _D_reached_1531, _G_H_1516, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, ____D_reached_1531_new_1557_nnz_count_1619_local_3856, finch_size(__active_1542_alt_1604, 0), finch_size(_G_L_1513, 1))
                            ____D_reached_1531_new_1557_nnz_count_1619_local_3856 = glam_release!(____D_reached_1531_new_1557_nnz_count_1619_local_3856, glam_args)
                            ___D_reached_1531_new_1557_use_dense_1629 = glam_release!(___D_reached_1531_new_1557_use_dense_1629, glam_args)
                            ___D_reached_1531_new_1557_stored_1635 = glam_nnz(__D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, 0)
                            ___D_reached_1531_new_1557_size_1636 = glam_size(__D_reached_1531_new_1557, 0)
                            ___D_reached_1531_new_1557_use_dense_1629 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_1531_new_1557_to_sparse_1637 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_to_sparse_1637, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_9248fec8d3ba4d1d95c7819e8b2703dc(___D_reached_1531_new_1557_stored_1635, ___D_reached_1531_new_1557_size_1636, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_use_dense_1629, ___D_reached_1531_new_1557_to_sparse_1637)
                            ___D_reached_1531_new_1557_size_1636 = glam_release!(___D_reached_1531_new_1557_size_1636, glam_args)
                            ___D_reached_1531_new_1557_stored_1635 = glam_release!(___D_reached_1531_new_1557_stored_1635, glam_args)
                            if ___D_reached_1531_new_1557_to_sparse_1637[]
                                ___D_reached_1531_new_1557_to_sparse_1637 = glam_release!(___D_reached_1531_new_1557_to_sparse_1637, glam_args)
                                ___D_reached_1531_new_1557_alt_1616 = glam_release!(___D_reached_1531_new_1557_alt_1616, glam_args)
                                ___D_reached_1531_new_1557_alt_1616 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1557, 0), ))
                                (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_0ee5b2bc79b94ee2a17d63c94c7602c2(__D_reached_1531_new_1557, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_alt_1616, finch_size(__D_reached_1531_new_1557, 0))
                            else
                                ___D_reached_1531_new_1557_to_sparse_1637 = glam_release!(___D_reached_1531_new_1557_to_sparse_1637, glam_args)
                            end
                        else
                            ___D_reached_1531_new_1557_alt_1616 = glam_release!(___D_reached_1531_new_1557_alt_1616, glam_args)
                            ___D_reached_1531_new_1557_alt_1616 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1513, 1), ))
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_1009d4861f51467090247b0ca8ecb8f2(__active_1542_alt_1604, _G_L_1513, ___D_reached_1531_new_1557_use_dense_1629, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, _D_reached_1531, _G_H_1516, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_alt_1616, finch_size(__active_1542_alt_1604, 0), finch_size(_G_L_1513, 1))
                        end
                        ___D_reached_1531_new_1557_in_dense_1618 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b9bb0f4801624d3ebca50d3c94100275(___D_reached_1531_new_1557_use_dense_1629, ___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_in_dense_1618)
                        ___D_reached_1531_new_1557_use_dense_1629 = glam_release!(___D_reached_1531_new_1557_use_dense_1629, glam_args)
                    end
                    if ___D_reached_1531_new_1557_in_dense_1618[]
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_f7906527df0a443693d575a661ae6ace(D, __D_reached_1531_new_1557, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, finch_size(D, 0))
                        __active_1542_size_1609 = glam_size(_active_1542, 0)
                        ___D_reached_1531_new_1557_stored_1610 = glam_nnz(__D_reached_1531_new_1557, ___D_reached_1531_new_1557_nnz_count_1619, 0)
                        __active_1542_est_1611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_1542_use_dense_1608 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_bc3694859db14a29b6df8bd119af447f(___D_reached_1531_new_1557_stored_1610, __active_1542_size_1609, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_est_1611, __active_1542_use_dense_1608)
                        ___D_reached_1531_new_1557_stored_1610 = glam_release!(___D_reached_1531_new_1557_stored_1610, glam_args)
                        __active_1542_est_1611 = glam_release!(__active_1542_est_1611, glam_args)
                        __active_1542_size_1609 = glam_release!(__active_1542_size_1609, glam_args)
                        if __active_1542_use_dense_1608[]
                            __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                            _active_1542 = glam_release!(_active_1542, glam_args)
                            _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_1531_new_1557, 0), ))
                            __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_1529_local_4292 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_4295 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_1542_nnz_count_1607_local_4298 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_2fc66647157b49a1aec5e26e93104807(__D_reached_1531_new_1557, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, _active_1542, __active_1542_nnz_count_1607, __lo_1529_local_4292, __hi_1530_local_4295, ___active_1542_nnz_count_1607_local_4298, finch_size(__D_reached_1531_new_1557, 0))
                            ___active_1542_nnz_count_1607_local_4298 = glam_release!(___active_1542_nnz_count_1607_local_4298, glam_args)
                            __active_1542_use_dense_1608 = glam_release!(__active_1542_use_dense_1608, glam_args)
                            __hi_1530_local_4295 = glam_release!(__hi_1530_local_4295, glam_args)
                            __lo_1529_local_4292 = glam_release!(__lo_1529_local_4292, glam_args)
                            __active_1542_stored_1612 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                            __active_1542_size_1613 = glam_size(_active_1542, 0)
                            __active_1542_use_dense_1608 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_1542_to_sparse_1614 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_to_sparse_1614, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_05bee93e638242f4a8027c7293e28d97(__active_1542_stored_1612, __active_1542_size_1613, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_use_dense_1608, __active_1542_to_sparse_1614)
                            __active_1542_size_1613 = glam_release!(__active_1542_size_1613, glam_args)
                            __active_1542_stored_1612 = glam_release!(__active_1542_stored_1612, glam_args)
                            if __active_1542_to_sparse_1614[]
                                __active_1542_to_sparse_1614 = glam_release!(__active_1542_to_sparse_1614, glam_args)
                                __active_1542_alt_1604 = glam_release!(__active_1542_alt_1604, glam_args)
                                __active_1542_alt_1604 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1542, 0), ))
                                (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b68f72cfd60e410cb1e744386d6eb640(_active_1542, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_alt_1604, finch_size(_active_1542, 0))
                            else
                                __active_1542_to_sparse_1614 = glam_release!(__active_1542_to_sparse_1614, glam_args)
                            end
                        else
                            __active_1542_alt_1604 = glam_release!(__active_1542_alt_1604, glam_args)
                            __active_1542_alt_1604 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1557, 0), ))
                            __lo_1529_local_4349 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_4352 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_f2912fb3eb7a4f81b0592b354aa7c09c(__D_reached_1531_new_1557, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _start_1510, __active_1542_alt_1604, __lo_1529_local_4349, __hi_1530_local_4352, finch_size(__D_reached_1531_new_1557, 0))
                            __hi_1530_local_4352 = glam_release!(__hi_1530_local_4352, glam_args)
                            __lo_1529_local_4349 = glam_release!(__lo_1529_local_4349, glam_args)
                        end
                    else
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_e7d4c387b3c64a8e8f2ad3640599eb7c(D, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, finch_size(D, 0))
                        __active_1542_size_1609 = glam_size(_active_1542, 0)
                        ___D_reached_1531_new_1557_stored_1610 = glam_dimension_size(___D_reached_1531_new_1557_alt_1616, 0)
                        __active_1542_est_1611 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_1542_use_dense_1608 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_bc3694859db14a29b6df8bd119af447f(___D_reached_1531_new_1557_stored_1610, __active_1542_size_1609, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_est_1611, __active_1542_use_dense_1608)
                        ___D_reached_1531_new_1557_stored_1610 = glam_release!(___D_reached_1531_new_1557_stored_1610, glam_args)
                        __active_1542_est_1611 = glam_release!(__active_1542_est_1611, glam_args)
                        __active_1542_size_1609 = glam_release!(__active_1542_size_1609, glam_args)
                        if __active_1542_use_dense_1608[]
                            __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                            _active_1542 = glam_release!(_active_1542, glam_args)
                            _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1531_new_1557_alt_1616, 0), ))
                            __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __lo_1529_local_4557 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_4560 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_1542_nnz_count_1607_local_4563 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_affd33d2e097484795655a7ff198f397(___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1557_in_dense_1618, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, _active_1542, __active_1542_nnz_count_1607, __lo_1529_local_4557, __hi_1530_local_4560, ___active_1542_nnz_count_1607_local_4563, finch_size(___D_reached_1531_new_1557_alt_1616, 0))
                            ___active_1542_nnz_count_1607_local_4563 = glam_release!(___active_1542_nnz_count_1607_local_4563, glam_args)
                            __active_1542_use_dense_1608 = glam_release!(__active_1542_use_dense_1608, glam_args)
                            __hi_1530_local_4560 = glam_release!(__hi_1530_local_4560, glam_args)
                            __lo_1529_local_4557 = glam_release!(__lo_1529_local_4557, glam_args)
                            __active_1542_stored_1612 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                            __active_1542_size_1613 = glam_size(_active_1542, 0)
                            __active_1542_use_dense_1608 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_1542_to_sparse_1614 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_to_sparse_1614, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_05bee93e638242f4a8027c7293e28d97(__active_1542_stored_1612, __active_1542_size_1613, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_use_dense_1608, __active_1542_to_sparse_1614)
                            __active_1542_size_1613 = glam_release!(__active_1542_size_1613, glam_args)
                            __active_1542_stored_1612 = glam_release!(__active_1542_stored_1612, glam_args)
                            if __active_1542_to_sparse_1614[]
                                __active_1542_to_sparse_1614 = glam_release!(__active_1542_to_sparse_1614, glam_args)
                                __active_1542_alt_1604 = glam_release!(__active_1542_alt_1604, glam_args)
                                __active_1542_alt_1604 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1542, 0), ))
                                (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b68f72cfd60e410cb1e744386d6eb640(_active_1542, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_alt_1604, finch_size(_active_1542, 0))
                            else
                                __active_1542_to_sparse_1614 = glam_release!(__active_1542_to_sparse_1614, glam_args)
                            end
                        else
                            __active_1542_alt_1604 = glam_release!(__active_1542_alt_1604, glam_args)
                            __active_1542_alt_1604 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1531_new_1557_alt_1616, 0), ))
                            __lo_1529_local_4614 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_4617 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_a17ed795a2964206a64c2fa5505de2cf(___D_reached_1531_new_1557_alt_1616, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1557_in_dense_1618, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _start_1510, __active_1542_alt_1604, __lo_1529_local_4614, __hi_1530_local_4617, finch_size(___D_reached_1531_new_1557_alt_1616, 0))
                            __hi_1530_local_4617 = glam_release!(__hi_1530_local_4617, glam_args)
                            __lo_1529_local_4614 = glam_release!(__lo_1529_local_4614, glam_args)
                        end
                    end
                    __active_1542_in_dense_1606 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_in_dense_1606, __active_1542_use_dense_1608, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_3595e7b038f34920a296250316a0a7d9(__active_1542_use_dense_1608, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_in_dense_1606)
                    if __active_1542_use_dense_1608[]
                        __active_1542_use_dense_1608 = glam_release!(__active_1542_use_dense_1608, glam_args)
                        _changed_1558 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_1529_local_4772 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_1530_local_4775 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_1558_local_4778 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_6655f6d8b69b46c9ace5bd6113b1b530(_active_1542, D, _lo_1529, _hi_1530, __D_bucket_1511_prev_1541, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, _changed_1558, __lo_1529_local_4772, __hi_1530_local_4775, __changed_1558_local_4778, finch_size(_active_1542, 0))
                        __changed_1558_local_4778 = glam_release!(__changed_1558_local_4778, glam_args)
                        __hi_1530_local_4775 = glam_release!(__hi_1530_local_4775, glam_args)
                        __lo_1529_local_4772 = glam_release!(__lo_1529_local_4772, glam_args)
                    else
                        __active_1542_use_dense_1608 = glam_release!(__active_1542_use_dense_1608, glam_args)
                        _changed_1558 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_1529_local_4832 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_1530_local_4835 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_1558_local_4838 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_bucket_1511_prev_1541, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_alt_1604, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _changed_1558, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_095995cb49664807bfd5bef67b85c1a3(__active_1542_alt_1604, D, _lo_1529, _hi_1530, __D_bucket_1511_prev_1541, ___D_reached_1531_new_1557_alt_1616, ___D_reached_1531_new_1557_in_dense_1618, __D_reached_1531_new_1557, __G_L_1513_stored_1624, __G_L_1513_stored_1633, __active_1542_in_dense_1606, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1542, _bucket_1527, _delta_1509, _start_1510, _changed_1558, __lo_1529_local_4832, __hi_1530_local_4835, __changed_1558_local_4838, finch_size(__active_1542_alt_1604, 0))
                        __changed_1558_local_4838 = glam_release!(__changed_1558_local_4838, glam_args)
                        __hi_1530_local_4835 = glam_release!(__hi_1530_local_4835, glam_args)
                        __lo_1529_local_4832 = glam_release!(__lo_1529_local_4832, glam_args)
                    end
                end
                _changed_1558 = glam_release!(_changed_1558, glam_args)
                __active_1542_in_alt_1615 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_1531_new_1557_in_dense_1618, __active_1542_in_alt_1615, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b91020394f864890ad4fe273a7b73dd3(__active_1542_in_dense_1606, ___D_reached_1531_new_1557_in_dense_1618, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_in_alt_1615)
                ___D_reached_1531_new_1557_alt_1616 = glam_release!(___D_reached_1531_new_1557_alt_1616, glam_args)
                ___D_reached_1531_new_1557_nnz_count_1619 = glam_release!(___D_reached_1531_new_1557_nnz_count_1619, glam_args)
                __D_bucket_1511_prev_1541 = glam_release!(__D_bucket_1511_prev_1541, glam_args)
                __D_reached_1531_new_1557 = glam_release!(__D_reached_1531_new_1557, glam_args)
                __G_L_1513_stored_1624 = glam_release!(__G_L_1513_stored_1624, glam_args)
                __G_L_1513_stored_1633 = glam_release!(__G_L_1513_stored_1633, glam_args)
                __active_1542_alt_1604 = glam_release!(__active_1542_alt_1604, glam_args)
                __active_1542_in_dense_1606 = glam_release!(__active_1542_in_dense_1606, glam_args)
                __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                _active_1542 = glam_release!(_active_1542, glam_args)
                if __active_1542_in_alt_1615[]
                    __active_1542_in_alt_1615 = glam_release!(__active_1542_in_alt_1615, glam_args)
                else
                    __active_1542_in_alt_1615 = glam_release!(__active_1542_in_alt_1615, glam_args)
                end
                ___D_reached_1531_new_1557_in_alt_1638 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_1531_new_1557_in_alt_1638, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_e8eb1e43c86c47bf849ef05da393f052(___D_reached_1531_new_1557_in_dense_1618, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1557_in_alt_1638)
                ___D_reached_1531_new_1557_in_dense_1618 = glam_release!(___D_reached_1531_new_1557_in_dense_1618, glam_args)
                if ___D_reached_1531_new_1557_in_alt_1638[]
                    ___D_reached_1531_new_1557_in_alt_1638 = glam_release!(___D_reached_1531_new_1557_in_alt_1638, glam_args)
                else
                    ___D_reached_1531_new_1557_in_alt_1638 = glam_release!(___D_reached_1531_new_1557_in_alt_1638, glam_args)
                end
                _D_bucket_1511 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __lo_1529_local_4897 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_1530_local_4900 = Finch.Scalar{0.0, Float64}(0.0)
                (_D_bucket_1511, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_f86c712351b447cf984da3217750ab0d(D, _lo_1529, _hi_1530, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, _D_bucket_1511, __lo_1529_local_4897, __hi_1530_local_4900, finch_size(D, 0))
                __hi_1530_local_4900 = glam_release!(__hi_1530_local_4900, glam_args)
                __lo_1529_local_4897 = glam_release!(__lo_1529_local_4897, glam_args)
                _hi_1530 = glam_release!(_hi_1530, glam_args)
                _lo_1529 = glam_release!(_lo_1529, glam_args)
                _init_arg_1562 = glam_size(_D_bucket_1511, 0)
                __D_bucket_1511_prev_1543 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_1511, 0), ))
                (__D_bucket_1511_prev_1543, _D_bucket_1511, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _init_arg_1562, _start_1510, D, ) = kernel_99d66005243e4a698844093878c981c9(_D_bucket_1511, _D_reached_1531, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _init_arg_1562, _start_1510, D, __D_bucket_1511_prev_1543, finch_size(_D_bucket_1511, 0))
                _active_1544 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1562[]))), Int(_init_arg_1562[])))
                __active_1544_nnz_count_1676 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_1544_nnz_count_1676 = glam_release!(__active_1544_nnz_count_1676, glam_args)
                _D_reached_heavy_1533 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_1516, 1), ))
                _remaining_1528 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_1535 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_1527_local_4974 = Finch.Scalar{0, Int64}(0)
                __start_1510_local_4977 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_1509_local_4980 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_1528_local_4983 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_1511_prev_1543, _D_reached_1531, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _condition_1535, _delta_1509, _init_arg_1562, _start_1510, D, ) = kernel_9d8f1c95f29d4c8ab079674e7a509bdd(_D_bucket_1511, _G_H_1516, D, _bucket_1527, _start_1510, _delta_1509, __D_bucket_1511_prev_1543, _D_reached_1531, _G_L_1513, _active_1544, _init_arg_1562, _D_reached_heavy_1533, _remaining_1528, _condition_1535, __bucket_1527_local_4974, __start_1510_local_4977, __delta_1509_local_4980, __remaining_1528_local_4983, finch_size(_D_bucket_1511, 0), finch_size(_G_H_1516, 1))
                __bucket_1527_local_4974 = glam_release!(__bucket_1527_local_4974, glam_args)
                __delta_1509_local_4980 = glam_release!(__delta_1509_local_4980, glam_args)
                __remaining_1528_local_4983 = glam_release!(__remaining_1528_local_4983, glam_args)
                __start_1510_local_4977 = glam_release!(__start_1510_local_4977, glam_args)
                _D_bucket_1511 = glam_release!(_D_bucket_1511, glam_args)
                _D_reached_heavy_1533 = glam_release!(_D_reached_heavy_1533, glam_args)
                _remaining_1528 = glam_release!(_remaining_1528, glam_args)
                _active_1542 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1562[]))), Int(_init_arg_1562[])))
                _init_arg_1562 = glam_release!(_init_arg_1562, glam_args)
                __active_1542_nnz_count_1607 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                _init_arg_1556 = glam_size(_D_reached_1531, 0)
                _D_reached_1531 = glam_release!(_D_reached_1531, glam_args)
                __D_reached_1531_new_1552 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1556[]))), Int(_init_arg_1556[])))
                _init_arg_1556 = glam_release!(_init_arg_1556, glam_args)
                ___D_reached_1531_new_1552_nnz_count_1653 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                _init_arg_1674 = glam_size(_active_1544, 0)
                __active_1544_alt_1673 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1674[]))), Int(_init_arg_1674[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1674[])), Finch.PlusOneVector(Int64[])))
                _init_arg_1674 = glam_release!(_init_arg_1674, glam_args)
                __active_1544_in_dense_1675 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __active_1544_alt_1673, __active_1544_in_dense_1675, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _condition_1535, _delta_1509, _start_1510, D, ) = kernel_9cfff9e4335544e1bd12581cbd7f264c(__D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _condition_1535, _delta_1509, _start_1510, D, __active_1544_in_dense_1675)
                _init_arg_1640 = glam_size(_active_1542, 0)
                _active_1542 = glam_release!(_active_1542, glam_args)
                __active_1542_alt_1639 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1640[]))), Int(_init_arg_1640[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1640[])), Finch.PlusOneVector(Int64[])))
                _init_arg_1640 = glam_release!(_init_arg_1640, glam_args)
                _init_arg_1651 = glam_size(__D_reached_1531_new_1552, 0)
                ___D_reached_1531_new_1552_alt_1650 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1651[]))), Int(_init_arg_1651[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1651[])), Finch.PlusOneVector(Int64[])))
                _init_arg_1651 = glam_release!(_init_arg_1651, glam_args)
                __G_L_1513_stored_1658 = glam_dimension_size(_G_L_1513, 1)
                __G_L_1513_stored_1667 = glam_dimension_size(_G_L_1513, 1)
                while _condition_1535[]
                    _condition_1535 = glam_release!(_condition_1535, glam_args)
                    _lo_1529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_1530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __D_bucket_1511_prev_1541 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _changed_1553 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_1542_in_dense_1641 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    ___D_reached_1531_new_1552_in_dense_1652 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    __lo_1529_local_5081 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_1530_local_5084 = Finch.Scalar{0.0, Float64}(0.0)
                    ___active_1542_nnz_count_1607_local_5087 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_dense_1641, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _changed_1553, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_2c8a64c2993b4d7cacadad947e68a34b(_start_1510, _bucket_1527, _delta_1509, D, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _lo_1529, _hi_1530, _active_1542, __D_bucket_1511_prev_1541, _changed_1553, __active_1542_in_dense_1641, ___D_reached_1531_new_1552_in_dense_1652, __active_1542_nnz_count_1607, __lo_1529_local_5081, __hi_1530_local_5084, ___active_1542_nnz_count_1607_local_5087, finch_size(D, 0))
                    ___active_1542_nnz_count_1607_local_5087 = glam_release!(___active_1542_nnz_count_1607_local_5087, glam_args)
                    __active_1544_in_dense_1675 = glam_release!(__active_1544_in_dense_1675, glam_args)
                    __hi_1530_local_5084 = glam_release!(__hi_1530_local_5084, glam_args)
                    __lo_1529_local_5081 = glam_release!(__lo_1529_local_5081, glam_args)
                    while _changed_1553[]
                        _changed_1553 = glam_release!(_changed_1553, glam_args)
                        ___D_reached_1531_new_1552_in_dense_1652 = glam_release!(___D_reached_1531_new_1552_in_dense_1652, glam_args)
                        if __active_1542_in_dense_1641[]
                            __active_1542_in_dense_1641 = glam_release!(__active_1542_in_dense_1641, glam_args)
                            ___D_reached_1531_new_1552_size_1655 = glam_size(__D_reached_1531_new_1552, 0)
                            __active_1542_stored_1656 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                            __G_L_1513_size_1657 = glam_size(_G_L_1513, 0)
                            ___D_reached_1531_new_1552_est_1659 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1531_new_1552_use_dense_1654 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b9060459ab8e44d3b6073c2e022186eb(__active_1542_stored_1656, __G_L_1513_size_1657, __G_L_1513_stored_1658, ___D_reached_1531_new_1552_size_1655, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_est_1659, ___D_reached_1531_new_1552_use_dense_1654)
                            ___D_reached_1531_new_1552_est_1659 = glam_release!(___D_reached_1531_new_1552_est_1659, glam_args)
                            ___D_reached_1531_new_1552_size_1655 = glam_release!(___D_reached_1531_new_1552_size_1655, glam_args)
                            __G_L_1513_size_1657 = glam_release!(__G_L_1513_size_1657, glam_args)
                            __active_1542_stored_1656 = glam_release!(__active_1542_stored_1656, glam_args)
                            if ___D_reached_1531_new_1552_use_dense_1654[]
                                ___D_reached_1531_new_1552_nnz_count_1653 = glam_release!(___D_reached_1531_new_1552_nnz_count_1653, glam_args)
                                __D_reached_1531_new_1552 = glam_release!(__D_reached_1531_new_1552, glam_args)
                                __D_reached_1531_new_1552 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1513, 1), ))
                                ___D_reached_1531_new_1552_nnz_count_1653 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ____D_reached_1531_new_1552_nnz_count_1653_local_5259 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_nnz_count_1653, ) = kernel_aa2ebeb2b73243e5b73fe5ddf3aef0ab(_active_1542, _G_L_1513, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, ____D_reached_1531_new_1552_nnz_count_1653_local_5259, finch_size(_active_1542, 0), finch_size(_G_L_1513, 1))
                                ____D_reached_1531_new_1552_nnz_count_1653_local_5259 = glam_release!(____D_reached_1531_new_1552_nnz_count_1653_local_5259, glam_args)
                                ___D_reached_1531_new_1552_use_dense_1654 = glam_release!(___D_reached_1531_new_1552_use_dense_1654, glam_args)
                                ___D_reached_1531_new_1552_stored_1660 = glam_nnz(__D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, 0)
                                ___D_reached_1531_new_1552_size_1661 = glam_size(__D_reached_1531_new_1552, 0)
                                ___D_reached_1531_new_1552_use_dense_1654 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                ___D_reached_1531_new_1552_to_sparse_1662 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_to_sparse_1662, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4a2f44efffe14653b7413d9993e13313(___D_reached_1531_new_1552_stored_1660, ___D_reached_1531_new_1552_size_1661, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_use_dense_1654, ___D_reached_1531_new_1552_to_sparse_1662)
                                ___D_reached_1531_new_1552_size_1661 = glam_release!(___D_reached_1531_new_1552_size_1661, glam_args)
                                ___D_reached_1531_new_1552_stored_1660 = glam_release!(___D_reached_1531_new_1552_stored_1660, glam_args)
                                if ___D_reached_1531_new_1552_to_sparse_1662[]
                                    ___D_reached_1531_new_1552_to_sparse_1662 = glam_release!(___D_reached_1531_new_1552_to_sparse_1662, glam_args)
                                    ___D_reached_1531_new_1552_alt_1650 = glam_release!(___D_reached_1531_new_1552_alt_1650, glam_args)
                                    ___D_reached_1531_new_1552_alt_1650 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1552, 0), ))
                                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_744e8eec4ba247189ae7b4b2a4629187(__D_reached_1531_new_1552, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_alt_1650, finch_size(__D_reached_1531_new_1552, 0))
                                else
                                    ___D_reached_1531_new_1552_to_sparse_1662 = glam_release!(___D_reached_1531_new_1552_to_sparse_1662, glam_args)
                                end
                            else
                                ___D_reached_1531_new_1552_alt_1650 = glam_release!(___D_reached_1531_new_1552_alt_1650, glam_args)
                                ___D_reached_1531_new_1552_alt_1650 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1513, 1), ))
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_acb4a8c900004f6a8da127eb74a2f398(_active_1542, _G_L_1513, ___D_reached_1531_new_1552_use_dense_1654, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_alt_1650, finch_size(_active_1542, 0), finch_size(_G_L_1513, 1))
                            end
                            ___D_reached_1531_new_1552_in_dense_1652 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_2c6251d3c9e64a04b87c1d3e2653ff69(___D_reached_1531_new_1552_use_dense_1654, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_in_dense_1652)
                            ___D_reached_1531_new_1552_use_dense_1654 = glam_release!(___D_reached_1531_new_1552_use_dense_1654, glam_args)
                        else
                            __active_1542_in_dense_1641 = glam_release!(__active_1542_in_dense_1641, glam_args)
                            ___D_reached_1531_new_1552_size_1664 = glam_size(__D_reached_1531_new_1552, 0)
                            ___active_1542_alt_1639_stored_1665 = glam_dimension_size(__active_1542_alt_1639, 0)
                            __G_L_1513_size_1666 = glam_size(_G_L_1513, 0)
                            ___D_reached_1531_new_1552_est_1668 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_1531_new_1552_use_dense_1663 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_9247de2286204afeb5a95ff5aa796371(___active_1542_alt_1639_stored_1665, __G_L_1513_size_1666, __G_L_1513_stored_1667, ___D_reached_1531_new_1552_size_1664, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_est_1668, ___D_reached_1531_new_1552_use_dense_1663)
                            ___D_reached_1531_new_1552_est_1668 = glam_release!(___D_reached_1531_new_1552_est_1668, glam_args)
                            ___D_reached_1531_new_1552_size_1664 = glam_release!(___D_reached_1531_new_1552_size_1664, glam_args)
                            ___active_1542_alt_1639_stored_1665 = glam_release!(___active_1542_alt_1639_stored_1665, glam_args)
                            __G_L_1513_size_1666 = glam_release!(__G_L_1513_size_1666, glam_args)
                            if ___D_reached_1531_new_1552_use_dense_1663[]
                                ___D_reached_1531_new_1552_nnz_count_1653 = glam_release!(___D_reached_1531_new_1552_nnz_count_1653, glam_args)
                                __D_reached_1531_new_1552 = glam_release!(__D_reached_1531_new_1552, glam_args)
                                __D_reached_1531_new_1552 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_1513, 1), ))
                                ___D_reached_1531_new_1552_nnz_count_1653 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ____D_reached_1531_new_1552_nnz_count_1653_local_5590 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_nnz_count_1653, ) = kernel_bd77021be5114de6b98c9f21e0f84ee8(__active_1542_alt_1639, _G_L_1513, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1544_alt_1673, _G_H_1516, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, ____D_reached_1531_new_1552_nnz_count_1653_local_5590, finch_size(__active_1542_alt_1639, 0), finch_size(_G_L_1513, 1))
                                ____D_reached_1531_new_1552_nnz_count_1653_local_5590 = glam_release!(____D_reached_1531_new_1552_nnz_count_1653_local_5590, glam_args)
                                ___D_reached_1531_new_1552_use_dense_1663 = glam_release!(___D_reached_1531_new_1552_use_dense_1663, glam_args)
                                ___D_reached_1531_new_1552_stored_1669 = glam_nnz(__D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, 0)
                                ___D_reached_1531_new_1552_size_1670 = glam_size(__D_reached_1531_new_1552, 0)
                                ___D_reached_1531_new_1552_use_dense_1663 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                ___D_reached_1531_new_1552_to_sparse_1671 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_to_sparse_1671, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4a2f44efffe14653b7413d9993e13313(___D_reached_1531_new_1552_stored_1669, ___D_reached_1531_new_1552_size_1670, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_use_dense_1663, ___D_reached_1531_new_1552_to_sparse_1671)
                                ___D_reached_1531_new_1552_size_1670 = glam_release!(___D_reached_1531_new_1552_size_1670, glam_args)
                                ___D_reached_1531_new_1552_stored_1669 = glam_release!(___D_reached_1531_new_1552_stored_1669, glam_args)
                                if ___D_reached_1531_new_1552_to_sparse_1671[]
                                    ___D_reached_1531_new_1552_to_sparse_1671 = glam_release!(___D_reached_1531_new_1552_to_sparse_1671, glam_args)
                                    ___D_reached_1531_new_1552_alt_1650 = glam_release!(___D_reached_1531_new_1552_alt_1650, glam_args)
                                    ___D_reached_1531_new_1552_alt_1650 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1552, 0), ))
                                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_744e8eec4ba247189ae7b4b2a4629187(__D_reached_1531_new_1552, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_alt_1650, finch_size(__D_reached_1531_new_1552, 0))
                                else
                                    ___D_reached_1531_new_1552_to_sparse_1671 = glam_release!(___D_reached_1531_new_1552_to_sparse_1671, glam_args)
                                end
                            else
                                ___D_reached_1531_new_1552_alt_1650 = glam_release!(___D_reached_1531_new_1552_alt_1650, glam_args)
                                ___D_reached_1531_new_1552_alt_1650 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_1513, 1), ))
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b1dd4c89e4a347a59c81b1bf2419554f(__active_1542_alt_1639, _G_L_1513, ___D_reached_1531_new_1552_use_dense_1663, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1544_alt_1673, _G_H_1516, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_alt_1650, finch_size(__active_1542_alt_1639, 0), finch_size(_G_L_1513, 1))
                            end
                            ___D_reached_1531_new_1552_in_dense_1652 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_2c6251d3c9e64a04b87c1d3e2653ff69(___D_reached_1531_new_1552_use_dense_1663, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_in_dense_1652)
                            ___D_reached_1531_new_1552_use_dense_1663 = glam_release!(___D_reached_1531_new_1552_use_dense_1663, glam_args)
                        end
                        if ___D_reached_1531_new_1552_in_dense_1652[]
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4cf78486dcd4476883f725364458f694(D, __D_reached_1531_new_1552, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, finch_size(D, 0))
                            __active_1542_size_1643 = glam_size(_active_1542, 0)
                            ___D_reached_1531_new_1552_stored_1644 = glam_nnz(__D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, 0)
                            __active_1542_est_1645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1542_use_dense_1642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4bf53cac6890456ab1311211a534f1c5(___D_reached_1531_new_1552_stored_1644, __active_1542_size_1643, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_est_1645, __active_1542_use_dense_1642)
                            ___D_reached_1531_new_1552_stored_1644 = glam_release!(___D_reached_1531_new_1552_stored_1644, glam_args)
                            __active_1542_est_1645 = glam_release!(__active_1542_est_1645, glam_args)
                            __active_1542_size_1643 = glam_release!(__active_1542_size_1643, glam_args)
                            if __active_1542_use_dense_1642[]
                                __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                                _active_1542 = glam_release!(_active_1542, glam_args)
                                _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_1531_new_1552, 0), ))
                                __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                __lo_1529_local_6080 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_1530_local_6083 = Finch.Scalar{0.0, Float64}(0.0)
                                ___active_1542_nnz_count_1607_local_6086 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_3ae4acab35ef40e3b185a072a06a67e0(__D_reached_1531_new_1552, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, _active_1542, __active_1542_nnz_count_1607, __lo_1529_local_6080, __hi_1530_local_6083, ___active_1542_nnz_count_1607_local_6086, finch_size(__D_reached_1531_new_1552, 0))
                                ___active_1542_nnz_count_1607_local_6086 = glam_release!(___active_1542_nnz_count_1607_local_6086, glam_args)
                                __active_1542_use_dense_1642 = glam_release!(__active_1542_use_dense_1642, glam_args)
                                __hi_1530_local_6083 = glam_release!(__hi_1530_local_6083, glam_args)
                                __lo_1529_local_6080 = glam_release!(__lo_1529_local_6080, glam_args)
                                __active_1542_stored_1646 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                                __active_1542_size_1647 = glam_size(_active_1542, 0)
                                __active_1542_use_dense_1642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_1542_to_sparse_1648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_to_sparse_1648, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_724cc76a4d1d414c8c4ff414e784781b(__active_1542_stored_1646, __active_1542_size_1647, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_use_dense_1642, __active_1542_to_sparse_1648)
                                __active_1542_size_1647 = glam_release!(__active_1542_size_1647, glam_args)
                                __active_1542_stored_1646 = glam_release!(__active_1542_stored_1646, glam_args)
                                if __active_1542_to_sparse_1648[]
                                    __active_1542_to_sparse_1648 = glam_release!(__active_1542_to_sparse_1648, glam_args)
                                    __active_1542_alt_1639 = glam_release!(__active_1542_alt_1639, glam_args)
                                    __active_1542_alt_1639 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1542, 0), ))
                                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_725059e1a44e4459b5f4c48040b35f59(_active_1542, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_alt_1639, finch_size(_active_1542, 0))
                                else
                                    __active_1542_to_sparse_1648 = glam_release!(__active_1542_to_sparse_1648, glam_args)
                                end
                            else
                                __active_1542_alt_1639 = glam_release!(__active_1542_alt_1639, glam_args)
                                __active_1542_alt_1639 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_1531_new_1552, 0), ))
                                __lo_1529_local_6143 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_1530_local_6146 = Finch.Scalar{0.0, Float64}(0.0)
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_ecb1e45dacd94e1693c7dbd67b65d53c(__D_reached_1531_new_1552, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _start_1510, __active_1542_alt_1639, __lo_1529_local_6143, __hi_1530_local_6146, finch_size(__D_reached_1531_new_1552, 0))
                                __hi_1530_local_6146 = glam_release!(__hi_1530_local_6146, glam_args)
                                __lo_1529_local_6143 = glam_release!(__lo_1529_local_6143, glam_args)
                            end
                        else
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_7457c2336b984f949c362fc91a32cfd4(D, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, finch_size(D, 0))
                            __active_1542_size_1643 = glam_size(_active_1542, 0)
                            ___D_reached_1531_new_1552_stored_1644 = glam_dimension_size(___D_reached_1531_new_1552_alt_1650, 0)
                            __active_1542_est_1645 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_1542_use_dense_1642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_4bf53cac6890456ab1311211a534f1c5(___D_reached_1531_new_1552_stored_1644, __active_1542_size_1643, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_est_1645, __active_1542_use_dense_1642)
                            ___D_reached_1531_new_1552_stored_1644 = glam_release!(___D_reached_1531_new_1552_stored_1644, glam_args)
                            __active_1542_est_1645 = glam_release!(__active_1542_est_1645, glam_args)
                            __active_1542_size_1643 = glam_release!(__active_1542_size_1643, glam_args)
                            if __active_1542_use_dense_1642[]
                                __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                                _active_1542 = glam_release!(_active_1542, glam_args)
                                _active_1542 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1531_new_1552_alt_1650, 0), ))
                                __active_1542_nnz_count_1607 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                __lo_1529_local_6375 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_1530_local_6378 = Finch.Scalar{0.0, Float64}(0.0)
                                ___active_1542_nnz_count_1607_local_6381 = Finch.Scalar{0, Int64}(0)
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_nnz_count_1607, ) = kernel_16ec8e8dce9b484fa475be4da3b719ff(___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, _active_1542, __active_1542_nnz_count_1607, __lo_1529_local_6375, __hi_1530_local_6378, ___active_1542_nnz_count_1607_local_6381, finch_size(___D_reached_1531_new_1552_alt_1650, 0))
                                ___active_1542_nnz_count_1607_local_6381 = glam_release!(___active_1542_nnz_count_1607_local_6381, glam_args)
                                __active_1542_use_dense_1642 = glam_release!(__active_1542_use_dense_1642, glam_args)
                                __hi_1530_local_6378 = glam_release!(__hi_1530_local_6378, glam_args)
                                __lo_1529_local_6375 = glam_release!(__lo_1529_local_6375, glam_args)
                                __active_1542_stored_1646 = glam_nnz(_active_1542, __active_1542_nnz_count_1607, 0)
                                __active_1542_size_1647 = glam_size(_active_1542, 0)
                                __active_1542_use_dense_1642 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_1542_to_sparse_1648 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_to_sparse_1648, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_724cc76a4d1d414c8c4ff414e784781b(__active_1542_stored_1646, __active_1542_size_1647, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_use_dense_1642, __active_1542_to_sparse_1648)
                                __active_1542_size_1647 = glam_release!(__active_1542_size_1647, glam_args)
                                __active_1542_stored_1646 = glam_release!(__active_1542_stored_1646, glam_args)
                                if __active_1542_to_sparse_1648[]
                                    __active_1542_to_sparse_1648 = glam_release!(__active_1542_to_sparse_1648, glam_args)
                                    __active_1542_alt_1639 = glam_release!(__active_1542_alt_1639, glam_args)
                                    __active_1542_alt_1639 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1542, 0), ))
                                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_725059e1a44e4459b5f4c48040b35f59(_active_1542, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_alt_1639, finch_size(_active_1542, 0))
                                else
                                    __active_1542_to_sparse_1648 = glam_release!(__active_1542_to_sparse_1648, glam_args)
                                end
                            else
                                __active_1542_alt_1639 = glam_release!(__active_1542_alt_1639, glam_args)
                                __active_1542_alt_1639 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_1531_new_1552_alt_1650, 0), ))
                                __lo_1529_local_6438 = Finch.Scalar{0.0, Float64}(0.0)
                                __hi_1530_local_6441 = Finch.Scalar{0.0, Float64}(0.0)
                                (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_ebd946396cc24eab85f2ff09e27479eb(___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1541, D, _lo_1529, _hi_1530, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _start_1510, __active_1542_alt_1639, __lo_1529_local_6438, __hi_1530_local_6441, finch_size(___D_reached_1531_new_1552_alt_1650, 0))
                                __hi_1530_local_6441 = glam_release!(__hi_1530_local_6441, glam_args)
                                __lo_1529_local_6438 = glam_release!(__lo_1529_local_6438, glam_args)
                            end
                        end
                        __active_1542_in_dense_1641 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_dense_1641, __active_1542_use_dense_1642, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_b44775cb49bb4749aac46d00352076a3(__active_1542_use_dense_1642, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_in_dense_1641)
                        if __active_1542_use_dense_1642[]
                            __active_1542_use_dense_1642 = glam_release!(__active_1542_use_dense_1642, glam_args)
                            _changed_1553 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __lo_1529_local_6614 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_6617 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_1553_local_6620 = Finch.Scalar{false, Bool}(false)
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_dense_1641, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _changed_1553, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_80c9e3c2431648a393898e45a1e23505(_active_1542, D, _lo_1529, _hi_1530, __D_bucket_1511_prev_1541, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_dense_1641, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, _changed_1553, __lo_1529_local_6614, __hi_1530_local_6617, __changed_1553_local_6620, finch_size(_active_1542, 0))
                            __changed_1553_local_6620 = glam_release!(__changed_1553_local_6620, glam_args)
                            __hi_1530_local_6617 = glam_release!(__hi_1530_local_6617, glam_args)
                            __lo_1529_local_6614 = glam_release!(__lo_1529_local_6614, glam_args)
                        else
                            __active_1542_use_dense_1642 = glam_release!(__active_1542_use_dense_1642, glam_args)
                            _changed_1553 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __lo_1529_local_6680 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_1530_local_6683 = Finch.Scalar{0.0, Float64}(0.0)
                            __changed_1553_local_6686 = Finch.Scalar{false, Bool}(false)
                            (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1541, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_dense_1641, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _changed_1553, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_00fa23051a644a0991173ff5bb815b56(__active_1542_alt_1639, D, _lo_1529, _hi_1530, __D_bucket_1511_prev_1541, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_in_dense_1641, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1542, _active_1544, _bucket_1527, _delta_1509, _start_1510, _changed_1553, __lo_1529_local_6680, __hi_1530_local_6683, __changed_1553_local_6686, finch_size(__active_1542_alt_1639, 0))
                            __changed_1553_local_6686 = glam_release!(__changed_1553_local_6686, glam_args)
                            __hi_1530_local_6683 = glam_release!(__hi_1530_local_6683, glam_args)
                            __lo_1529_local_6680 = glam_release!(__lo_1529_local_6680, glam_args)
                        end
                    end
                    _changed_1553 = glam_release!(_changed_1553, glam_args)
                    __active_1542_in_alt_1649 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1542_in_alt_1649, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_c39ae49576044c04917220b98abe2898(__active_1542_in_dense_1641, ___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_dense_1652, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __active_1542_in_alt_1649)
                    __D_bucket_1511_prev_1541 = glam_release!(__D_bucket_1511_prev_1541, glam_args)
                    __active_1542_in_dense_1641 = glam_release!(__active_1542_in_dense_1641, glam_args)
                    __active_1542_nnz_count_1607 = glam_release!(__active_1542_nnz_count_1607, glam_args)
                    _active_1542 = glam_release!(_active_1542, glam_args)
                    if __active_1542_in_alt_1649[]
                        __active_1542_in_alt_1649 = glam_release!(__active_1542_in_alt_1649, glam_args)
                    else
                        __active_1542_in_alt_1649 = glam_release!(__active_1542_in_alt_1649, glam_args)
                    end
                    ___D_reached_1531_new_1552_in_alt_1672 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1531_new_1552_alt_1650, ___D_reached_1531_new_1552_in_alt_1672, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ) = kernel_2430f9208bbe4cda8bfce12922ec002b(___D_reached_1531_new_1552_in_dense_1652, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_in_alt_1672)
                    ___D_reached_1531_new_1552_in_dense_1652 = glam_release!(___D_reached_1531_new_1552_in_dense_1652, glam_args)
                    if ___D_reached_1531_new_1552_in_alt_1672[]
                        ___D_reached_1531_new_1552_in_alt_1672 = glam_release!(___D_reached_1531_new_1552_in_alt_1672, glam_args)
                        ___D_reached_1531_new_1552_nnz_count_1653 = glam_release!(___D_reached_1531_new_1552_nnz_count_1653, glam_args)
                        __D_reached_1531_new_1552 = glam_release!(__D_reached_1531_new_1552, glam_args)
                        __D_reached_1531_new_1552 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_1531_new_1552_alt_1650, 0), ))
                        ___D_reached_1531_new_1552_nnz_count_1653 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ____D_reached_1531_new_1552_nnz_count_1653_local_6782 = Finch.Scalar{0, Int64}(0)
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, ___D_reached_1531_new_1552_nnz_count_1653, ) = kernel_329e1627898d48d4a37230000ed5022a(___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _hi_1530, _lo_1529, _start_1510, D, __D_reached_1531_new_1552, ___D_reached_1531_new_1552_nnz_count_1653, ____D_reached_1531_new_1552_nnz_count_1653_local_6782, finch_size(___D_reached_1531_new_1552_alt_1650, 0))
                        ____D_reached_1531_new_1552_nnz_count_1653_local_6782 = glam_release!(____D_reached_1531_new_1552_nnz_count_1653_local_6782, glam_args)
                    else
                        ___D_reached_1531_new_1552_in_alt_1672 = glam_release!(___D_reached_1531_new_1552_in_alt_1672, glam_args)
                    end
                    _D_bucket_1511 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __lo_1529_local_6832 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_1530_local_6835 = Finch.Scalar{0.0, Float64}(0.0)
                    (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_131108e746ab4b71bbfd0d2788fb0656(D, _lo_1529, _hi_1530, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, _D_bucket_1511, __lo_1529_local_6832, __hi_1530_local_6835, finch_size(D, 0))
                    __hi_1530_local_6835 = glam_release!(__hi_1530_local_6835, glam_args)
                    __lo_1529_local_6832 = glam_release!(__lo_1529_local_6832, glam_args)
                    _hi_1530 = glam_release!(_hi_1530, glam_args)
                    _lo_1529 = glam_release!(_lo_1529, glam_args)
                    __active_1544_size_1678 = glam_size(_active_1544, 0)
                    __D_bucket_1511_stored_1679 = glam_dimension_size(_D_bucket_1511, 0)
                    __active_1544_est_1680 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_1544_use_dense_1677 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_6c9d5d2461af49279614d40312e580cd(__D_bucket_1511_stored_1679, __active_1544_size_1678, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_est_1680, __active_1544_use_dense_1677)
                    __D_bucket_1511_stored_1679 = glam_release!(__D_bucket_1511_stored_1679, glam_args)
                    __active_1544_est_1680 = glam_release!(__active_1544_est_1680, glam_args)
                    __active_1544_size_1678 = glam_release!(__active_1544_size_1678, glam_args)
                    if __active_1544_use_dense_1677[]
                        _active_1544 = glam_release!(_active_1544, glam_args)
                        _active_1544 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_1511_prev_1543, 0), ))
                        __active_1544_nnz_count_1676 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_1544_nnz_count_1676_local_6933 = Finch.Scalar{0, Int64}(0)
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_nnz_count_1676, ) = kernel_87adcfea5e5c4cbc94bf12bec8250232(__D_bucket_1511_prev_1543, _D_bucket_1511, ___D_reached_1531_new_1552_alt_1650, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, D, _active_1544, __active_1544_nnz_count_1676, ___active_1544_nnz_count_1676_local_6933, finch_size(__D_bucket_1511_prev_1543, 0))
                        ___active_1544_nnz_count_1676_local_6933 = glam_release!(___active_1544_nnz_count_1676_local_6933, glam_args)
                        __active_1544_use_dense_1677 = glam_release!(__active_1544_use_dense_1677, glam_args)
                        __active_1544_stored_1681 = glam_nnz(_active_1544, __active_1544_nnz_count_1676, 0)
                        __active_1544_nnz_count_1676 = glam_release!(__active_1544_nnz_count_1676, glam_args)
                        __active_1544_size_1682 = glam_size(_active_1544, 0)
                        __active_1544_use_dense_1677 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_1544_to_sparse_1683 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_to_sparse_1683, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_d2f9c0d1cf844320bc0f12740b69fecf(__active_1544_stored_1681, __active_1544_size_1682, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_use_dense_1677, __active_1544_to_sparse_1683)
                        __active_1544_size_1682 = glam_release!(__active_1544_size_1682, glam_args)
                        __active_1544_stored_1681 = glam_release!(__active_1544_stored_1681, glam_args)
                        if __active_1544_to_sparse_1683[]
                            __active_1544_to_sparse_1683 = glam_release!(__active_1544_to_sparse_1683, glam_args)
                            __active_1544_alt_1673 = glam_release!(__active_1544_alt_1673, glam_args)
                            __active_1544_alt_1673 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1544, 0), ))
                            (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_5a49b8a22992434d9ab0a79b545792ea(_active_1544, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_alt_1673, finch_size(_active_1544, 0))
                        else
                            __active_1544_to_sparse_1683 = glam_release!(__active_1544_to_sparse_1683, glam_args)
                        end
                    else
                        __active_1544_alt_1673 = glam_release!(__active_1544_alt_1673, glam_args)
                        __active_1544_alt_1673 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_1511_prev_1543, 0), ))
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_a474da5faac54d2dbb7d3e60c54396e4(__D_bucket_1511_prev_1543, _D_bucket_1511, ___D_reached_1531_new_1552_alt_1650, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_use_dense_1677, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_alt_1673, finch_size(__D_bucket_1511_prev_1543, 0))
                    end
                    __active_1544_in_dense_1675 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, __active_1544_use_dense_1677, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_91b0208d77a24e149f3e8893d8c26477(__active_1544_use_dense_1677, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, _D_bucket_1511, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, __active_1544_in_dense_1675)
                    if __active_1544_use_dense_1677[]
                        __active_1544_use_dense_1677 = glam_release!(__active_1544_use_dense_1677, glam_args)
                        _D_reached_heavy_1533 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_1516, 1), ))
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, _D_reached_heavy_1533, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_e41427b5b9534d0ca6ce34c9c20f8bce(_active_1544, _D_bucket_1511, __D_bucket_1511_prev_1543, _G_H_1516, ___D_reached_1531_new_1552_alt_1650, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, _G_L_1513, _bucket_1527, _delta_1509, _start_1510, D, _D_reached_heavy_1533, finch_size(_active_1544, 0), finch_size(_G_H_1516, 1))
                        _D_bucket_1511 = glam_release!(_D_bucket_1511, glam_args)
                    else
                        __active_1544_use_dense_1677 = glam_release!(__active_1544_use_dense_1677, glam_args)
                        _D_reached_heavy_1533 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_1516, 1), ))
                        (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, _D_reached_heavy_1533, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, ) = kernel_a2ffeccc77be4431b03f618615c23fae(__active_1544_alt_1673, _D_bucket_1511, __D_bucket_1511_prev_1543, _G_H_1516, ___D_reached_1531_new_1552_alt_1650, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_in_dense_1675, _G_L_1513, _active_1544, _bucket_1527, _delta_1509, _start_1510, D, _D_reached_heavy_1533, finch_size(__active_1544_alt_1673, 0), finch_size(_G_H_1516, 1))
                        _D_bucket_1511 = glam_release!(_D_bucket_1511, glam_args)
                    end
                    _remaining_1528 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_1535 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_1527_local_7272 = Finch.Scalar{0, Int64}(0)
                    __start_1510_local_7275 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_1509_local_7278 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_1528_local_7281 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, _G_H_1516, _G_L_1513, _active_1544, _bucket_1527, _condition_1535, _delta_1509, _start_1510, D, ) = kernel_9a95dc62d604497ea864034b5822685e(D, _D_reached_heavy_1533, _bucket_1527, _start_1510, _delta_1509, ___D_reached_1531_new_1552_alt_1650, __D_bucket_1511_prev_1543, __D_reached_1531_new_1552, __G_L_1513_stored_1658, __G_L_1513_stored_1667, __active_1542_alt_1639, __active_1544_alt_1673, __active_1544_in_dense_1675, _G_H_1516, _G_L_1513, _active_1544, _remaining_1528, _condition_1535, __bucket_1527_local_7272, __start_1510_local_7275, __delta_1509_local_7278, __remaining_1528_local_7281, finch_size(D, 0))
                    __bucket_1527_local_7272 = glam_release!(__bucket_1527_local_7272, glam_args)
                    __delta_1509_local_7278 = glam_release!(__delta_1509_local_7278, glam_args)
                    __remaining_1528_local_7281 = glam_release!(__remaining_1528_local_7281, glam_args)
                    __start_1510_local_7275 = glam_release!(__start_1510_local_7275, glam_args)
                    _D_reached_heavy_1533 = glam_release!(_D_reached_heavy_1533, glam_args)
                    _remaining_1528 = glam_release!(_remaining_1528, glam_args)
                end
                _condition_1535 = glam_release!(_condition_1535, glam_args)
                __active_1544_in_alt_1684 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_1544_in_alt_1684, D, ) = kernel_019300dc61a5462185d7dd001d854613(__active_1544_in_dense_1675, D, __active_1544_in_alt_1684)
                ___D_reached_1531_new_1552_alt_1650 = glam_release!(___D_reached_1531_new_1552_alt_1650, glam_args)
                ___D_reached_1531_new_1552_nnz_count_1653 = glam_release!(___D_reached_1531_new_1552_nnz_count_1653, glam_args)
                __D_bucket_1511_prev_1543 = glam_release!(__D_bucket_1511_prev_1543, glam_args)
                __D_reached_1531_new_1552 = glam_release!(__D_reached_1531_new_1552, glam_args)
                __G_L_1513_stored_1658 = glam_release!(__G_L_1513_stored_1658, glam_args)
                __G_L_1513_stored_1667 = glam_release!(__G_L_1513_stored_1667, glam_args)
                __active_1542_alt_1639 = glam_release!(__active_1542_alt_1639, glam_args)
                __active_1544_alt_1673 = glam_release!(__active_1544_alt_1673, glam_args)
                __active_1544_in_dense_1675 = glam_release!(__active_1544_in_dense_1675, glam_args)
                _G_H_1516 = glam_release!(_G_H_1516, glam_args)
                _G_L_1513 = glam_release!(_G_L_1513, glam_args)
                _active_1544 = glam_release!(_active_1544, glam_args)
                _bucket_1527 = glam_release!(_bucket_1527, glam_args)
                _delta_1509 = glam_release!(_delta_1509, glam_args)
                _start_1510 = glam_release!(_start_1510, glam_args)
                if __active_1544_in_alt_1684[]
                    __active_1544_in_alt_1684 = glam_release!(__active_1544_in_alt_1684, glam_args)
                else
                    __active_1544_in_alt_1684 = glam_release!(__active_1544_in_alt_1684, glam_args)
                end
                break
            end
            _condition_1535 = glam_release!(_condition_1535, glam_args)
            _D_reached_1531 = glam_release!(_D_reached_1531, glam_args)
            _G_H_1516 = glam_release!(_G_H_1516, glam_args)
            _G_L_1513 = glam_release!(_G_L_1513, glam_args)
            _bucket_1527 = glam_release!(_bucket_1527, glam_args)
            _delta_1509 = glam_release!(_delta_1509, glam_args)
            _start_1510 = glam_release!(_start_1510, glam_args)
        end
    else
        _condition_1538 = glam_release!(_condition_1538, glam_args)
        _active_1546 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_1545 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        __active_1546_nnz_count_1688 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        ___active_1546_nnz_count_1688_local_1777 = Finch.Scalar{0, Int64}(0)
        (_D_prev_1545, _active_1546, D, D_new, G, __active_1546_nnz_count_1688, ) = kernel_34f8d5f5018149598ca8a6e39fef42c7(D, D_new, G, _active_1546, _D_prev_1545, __active_1546_nnz_count_1688, ___active_1546_nnz_count_1688_local_1777, finch_size(D, 0))
        ___active_1546_nnz_count_1688_local_1777 = glam_release!(___active_1546_nnz_count_1688_local_1777, glam_args)
        _init_arg_1568 = glam_size(D_new, 0)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_1564 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1568[]))), Int(_init_arg_1568[])))
        _init_arg_1568 = glam_release!(_init_arg_1568, glam_args)
        __D_new_new_1564_nnz_count_1701 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_1565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_new_1564, _D_prev_1545, _active_1546, _changed_1565, D, G, ) = kernel_3652763defe04b03badb6c9f640fcbc0(_D_new_new_1564, _D_prev_1545, _active_1546, D, G, _changed_1565)
        _init_arg_1686 = glam_size(_active_1546, 0)
        __active_1546_alt_1685 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1686[]))), Int(_init_arg_1686[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1686[])), Finch.PlusOneVector(Int64[])))
        _init_arg_1686 = glam_release!(_init_arg_1686, glam_args)
        __active_1546_in_dense_1687 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _D_prev_1545, _active_1546, _changed_1565, D, G, ) = kernel_b7562b79703d4f54b1f65c821a7976f9(__active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _active_1546, _changed_1565, D, G, __active_1546_in_dense_1687)
        _init_arg_1699 = glam_size(_D_new_new_1564, 0)
        __D_new_new_1564_alt_1698 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_1699[]))), Int(_init_arg_1699[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_1699[])), Finch.PlusOneVector(Int64[])))
        _init_arg_1699 = glam_release!(_init_arg_1699, glam_args)
        __D_new_new_1564_in_dense_1700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _D_prev_1545, _active_1546, _changed_1565, D, G, ) = kernel_cfca4ae8c380483db2b50f0b8887fb65(__D_new_new_1564_alt_1698, __active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _D_prev_1545, _active_1546, _changed_1565, D, G, __D_new_new_1564_in_dense_1700)
        _G_stored_1706 = glam_dimension_size(G, 1)
        _G_stored_1715 = glam_dimension_size(G, 1)
        while _changed_1565[]
            _changed_1565 = glam_release!(_changed_1565, glam_args)
            __D_new_new_1564_in_dense_1700 = glam_release!(__D_new_new_1564_in_dense_1700, glam_args)
            if __active_1546_in_dense_1687[]
                __active_1546_in_dense_1687 = glam_release!(__active_1546_in_dense_1687, glam_args)
                __D_new_new_1564_size_1703 = glam_size(_D_new_new_1564, 0)
                __active_1546_stored_1704 = glam_nnz(_active_1546, __active_1546_nnz_count_1688, 0)
                _G_size_1705 = glam_size(G, 0)
                __D_new_new_1564_est_1707 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_1564_use_dense_1702 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_01d939cdf8ae42fba759132ea9f5f663(__active_1546_stored_1704, _G_size_1705, _G_stored_1706, __D_new_new_1564_size_1703, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_est_1707, __D_new_new_1564_use_dense_1702)
                __D_new_new_1564_est_1707 = glam_release!(__D_new_new_1564_est_1707, glam_args)
                __D_new_new_1564_size_1703 = glam_release!(__D_new_new_1564_size_1703, glam_args)
                __active_1546_stored_1704 = glam_release!(__active_1546_stored_1704, glam_args)
                _G_size_1705 = glam_release!(_G_size_1705, glam_args)
                if __D_new_new_1564_use_dense_1702[]
                    __D_new_new_1564_nnz_count_1701 = glam_release!(__D_new_new_1564_nnz_count_1701, glam_args)
                    _D_new_new_1564 = glam_release!(_D_new_new_1564, glam_args)
                    _D_new_new_1564 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_1564_nnz_count_1701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___D_new_new_1564_nnz_count_1701_local_7429 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_nnz_count_1701, ) = kernel_5bf6c868ad034d8ca7940baa3f1d5a71(_active_1546, G, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_prev_1545, _G_stored_1706, _G_stored_1715, D, _D_new_new_1564, __D_new_new_1564_nnz_count_1701, ___D_new_new_1564_nnz_count_1701_local_7429, finch_size(_active_1546, 0), finch_size(G, 1))
                    ___D_new_new_1564_nnz_count_1701_local_7429 = glam_release!(___D_new_new_1564_nnz_count_1701_local_7429, glam_args)
                    __D_new_new_1564_use_dense_1702 = glam_release!(__D_new_new_1564_use_dense_1702, glam_args)
                    __D_new_new_1564_stored_1708 = glam_nnz(_D_new_new_1564, __D_new_new_1564_nnz_count_1701, 0)
                    __D_new_new_1564_size_1709 = glam_size(_D_new_new_1564, 0)
                    __D_new_new_1564_use_dense_1702 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_1564_to_sparse_1710 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_to_sparse_1710, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_f713248a2b9e4ff3874ffe356af809fd(__D_new_new_1564_stored_1708, __D_new_new_1564_size_1709, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_use_dense_1702, __D_new_new_1564_to_sparse_1710)
                    __D_new_new_1564_size_1709 = glam_release!(__D_new_new_1564_size_1709, glam_args)
                    __D_new_new_1564_stored_1708 = glam_release!(__D_new_new_1564_stored_1708, glam_args)
                    if __D_new_new_1564_to_sparse_1710[]
                        __D_new_new_1564_to_sparse_1710 = glam_release!(__D_new_new_1564_to_sparse_1710, glam_args)
                        __D_new_new_1564_alt_1698 = glam_release!(__D_new_new_1564_alt_1698, glam_args)
                        __D_new_new_1564_alt_1698 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1564, 0), ))
                        (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_4c703edbe613460d9f2dd9fc23230bb6(_D_new_new_1564, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_alt_1698, finch_size(_D_new_new_1564, 0))
                    else
                        __D_new_new_1564_to_sparse_1710 = glam_release!(__D_new_new_1564_to_sparse_1710, glam_args)
                    end
                else
                    __D_new_new_1564_alt_1698 = glam_release!(__D_new_new_1564_alt_1698, glam_args)
                    __D_new_new_1564_alt_1698 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_185bf6f9d31a4a948dcd5ea0dfb08446(_active_1546, G, __D_new_new_1564_use_dense_1702, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, D, __D_new_new_1564_alt_1698, finch_size(_active_1546, 0), finch_size(G, 1))
                end
                __D_new_new_1564_in_dense_1700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_0342e9598e244eda873ddf36aec3fd8d(__D_new_new_1564_use_dense_1702, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_in_dense_1700)
                __D_new_new_1564_use_dense_1702 = glam_release!(__D_new_new_1564_use_dense_1702, glam_args)
            else
                __active_1546_in_dense_1687 = glam_release!(__active_1546_in_dense_1687, glam_args)
                __D_new_new_1564_size_1712 = glam_size(_D_new_new_1564, 0)
                ___active_1546_alt_1685_stored_1713 = glam_dimension_size(__active_1546_alt_1685, 0)
                _G_size_1714 = glam_size(G, 0)
                __D_new_new_1564_est_1716 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_1564_use_dense_1711 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1711, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_0a85e3ab54664d809a2379ec7e34a75e(___active_1546_alt_1685_stored_1713, _G_size_1714, _G_stored_1715, __D_new_new_1564_size_1712, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _active_1546, D, G, __D_new_new_1564_est_1716, __D_new_new_1564_use_dense_1711)
                ___active_1546_alt_1685_stored_1713 = glam_release!(___active_1546_alt_1685_stored_1713, glam_args)
                __D_new_new_1564_est_1716 = glam_release!(__D_new_new_1564_est_1716, glam_args)
                __D_new_new_1564_size_1712 = glam_release!(__D_new_new_1564_size_1712, glam_args)
                _G_size_1714 = glam_release!(_G_size_1714, glam_args)
                if __D_new_new_1564_use_dense_1711[]
                    __D_new_new_1564_nnz_count_1701 = glam_release!(__D_new_new_1564_nnz_count_1701, glam_args)
                    _D_new_new_1564 = glam_release!(_D_new_new_1564, glam_args)
                    _D_new_new_1564 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_1564_nnz_count_1701 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___D_new_new_1564_nnz_count_1701_local_7622 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_nnz_count_1701, ) = kernel_769cfd3f3d2d468eaec26e9c391e3b22(__active_1546_alt_1685, G, __D_new_new_1564_alt_1698, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, _D_new_new_1564, __D_new_new_1564_nnz_count_1701, ___D_new_new_1564_nnz_count_1701_local_7622, finch_size(__active_1546_alt_1685, 0), finch_size(G, 1))
                    ___D_new_new_1564_nnz_count_1701_local_7622 = glam_release!(___D_new_new_1564_nnz_count_1701_local_7622, glam_args)
                    __D_new_new_1564_use_dense_1711 = glam_release!(__D_new_new_1564_use_dense_1711, glam_args)
                    __D_new_new_1564_stored_1717 = glam_nnz(_D_new_new_1564, __D_new_new_1564_nnz_count_1701, 0)
                    __D_new_new_1564_size_1718 = glam_size(_D_new_new_1564, 0)
                    __D_new_new_1564_use_dense_1711 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_1564_to_sparse_1719 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_to_sparse_1719, __D_new_new_1564_use_dense_1711, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_f713248a2b9e4ff3874ffe356af809fd(__D_new_new_1564_stored_1717, __D_new_new_1564_size_1718, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_use_dense_1711, __D_new_new_1564_to_sparse_1719)
                    __D_new_new_1564_size_1718 = glam_release!(__D_new_new_1564_size_1718, glam_args)
                    __D_new_new_1564_stored_1717 = glam_release!(__D_new_new_1564_stored_1717, glam_args)
                    if __D_new_new_1564_to_sparse_1719[]
                        __D_new_new_1564_to_sparse_1719 = glam_release!(__D_new_new_1564_to_sparse_1719, glam_args)
                        __D_new_new_1564_alt_1698 = glam_release!(__D_new_new_1564_alt_1698, glam_args)
                        __D_new_new_1564_alt_1698 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1564, 0), ))
                        (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1711, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_4c703edbe613460d9f2dd9fc23230bb6(_D_new_new_1564, __D_new_new_1564_use_dense_1711, __active_1546_alt_1685, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_alt_1698, finch_size(_D_new_new_1564, 0))
                    else
                        __D_new_new_1564_to_sparse_1719 = glam_release!(__D_new_new_1564_to_sparse_1719, glam_args)
                    end
                else
                    __D_new_new_1564_alt_1698 = glam_release!(__D_new_new_1564_alt_1698, glam_args)
                    __D_new_new_1564_alt_1698 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_use_dense_1711, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_c36944b4f01540b09e9fb936f56e60bc(__active_1546_alt_1685, G, __D_new_new_1564_use_dense_1711, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, __D_new_new_1564_alt_1698, finch_size(__active_1546_alt_1685, 0), finch_size(G, 1))
                end
                __D_new_new_1564_in_dense_1700 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_0342e9598e244eda873ddf36aec3fd8d(__D_new_new_1564_use_dense_1711, __D_new_new_1564_alt_1698, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __D_new_new_1564_in_dense_1700)
                __D_new_new_1564_use_dense_1711 = glam_release!(__D_new_new_1564_use_dense_1711, glam_args)
            end
            if __D_new_new_1564_in_dense_1700[]
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_98c1c0a186754caf82ce919ea5124358(D, _D_new_new_1564, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, G, finch_size(D, 0))
                __active_1546_size_1690 = glam_size(_active_1546, 0)
                _D_stored_1691 = glam_dimension_size(D, 0)
                __D_new_new_1564_stored_1692 = glam_nnz(_D_new_new_1564, __D_new_new_1564_nnz_count_1701, 0)
                __active_1546_est_1693 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1546_use_dense_1689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_2d05dc6146f449f18f6df111a41adfb1(_D_stored_1691, __D_new_new_1564_stored_1692, __active_1546_size_1690, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_est_1693, __active_1546_use_dense_1689)
                __D_new_new_1564_stored_1692 = glam_release!(__D_new_new_1564_stored_1692, glam_args)
                __active_1546_est_1693 = glam_release!(__active_1546_est_1693, glam_args)
                __active_1546_size_1690 = glam_release!(__active_1546_size_1690, glam_args)
                _D_stored_1691 = glam_release!(_D_stored_1691, glam_args)
                if __active_1546_use_dense_1689[]
                    __active_1546_nnz_count_1688 = glam_release!(__active_1546_nnz_count_1688, glam_args)
                    _active_1546 = glam_release!(_active_1546, glam_args)
                    _active_1546 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_1564, 0), ))
                    __active_1546_nnz_count_1688 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_1546_nnz_count_1688_local_7907 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_nnz_count_1688, ) = kernel_f5396cf261a04ebbabe83bdbcbe6eb74(_D_new_new_1564, _D_prev_1545, D, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _G_stored_1706, _G_stored_1715, G, _active_1546, __active_1546_nnz_count_1688, ___active_1546_nnz_count_1688_local_7907, finch_size(_D_new_new_1564, 0))
                    ___active_1546_nnz_count_1688_local_7907 = glam_release!(___active_1546_nnz_count_1688_local_7907, glam_args)
                    __active_1546_use_dense_1689 = glam_release!(__active_1546_use_dense_1689, glam_args)
                    __active_1546_stored_1694 = glam_nnz(_active_1546, __active_1546_nnz_count_1688, 0)
                    __active_1546_size_1695 = glam_size(_active_1546, 0)
                    __active_1546_use_dense_1689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_1546_to_sparse_1696 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_to_sparse_1696, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_633cb5c20b1e4288aaf91d0bd5548e9a(__active_1546_stored_1694, __active_1546_size_1695, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_use_dense_1689, __active_1546_to_sparse_1696)
                    __active_1546_size_1695 = glam_release!(__active_1546_size_1695, glam_args)
                    __active_1546_stored_1694 = glam_release!(__active_1546_stored_1694, glam_args)
                    if __active_1546_to_sparse_1696[]
                        __active_1546_to_sparse_1696 = glam_release!(__active_1546_to_sparse_1696, glam_args)
                        __active_1546_alt_1685 = glam_release!(__active_1546_alt_1685, glam_args)
                        __active_1546_alt_1685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1546, 0), ))
                        (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_4aa91365af1c45099485940e823ae087(_active_1546, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, D, G, __active_1546_alt_1685, finch_size(_active_1546, 0))
                    else
                        __active_1546_to_sparse_1696 = glam_release!(__active_1546_to_sparse_1696, glam_args)
                    end
                else
                    __active_1546_alt_1685 = glam_release!(__active_1546_alt_1685, glam_args)
                    __active_1546_alt_1685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_1564, 0), ))
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_6d0658465330410b816fa87dd4a85e58(_D_new_new_1564, _D_prev_1545, D, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_use_dense_1689, _G_stored_1706, _G_stored_1715, _active_1546, G, __active_1546_alt_1685, finch_size(_D_new_new_1564, 0))
                end
            else
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_c9cd447cc4dc4eaa88f15421ab111d98(D, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, G, finch_size(D, 0))
                __active_1546_size_1690 = glam_size(_active_1546, 0)
                _D_stored_1691 = glam_dimension_size(D, 0)
                __D_new_new_1564_stored_1692 = glam_dimension_size(__D_new_new_1564_alt_1698, 0)
                __active_1546_est_1693 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_1546_use_dense_1689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_2d05dc6146f449f18f6df111a41adfb1(_D_stored_1691, __D_new_new_1564_stored_1692, __active_1546_size_1690, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_est_1693, __active_1546_use_dense_1689)
                __D_new_new_1564_stored_1692 = glam_release!(__D_new_new_1564_stored_1692, glam_args)
                __active_1546_est_1693 = glam_release!(__active_1546_est_1693, glam_args)
                __active_1546_size_1690 = glam_release!(__active_1546_size_1690, glam_args)
                _D_stored_1691 = glam_release!(_D_stored_1691, glam_args)
                if __active_1546_use_dense_1689[]
                    __active_1546_nnz_count_1688 = glam_release!(__active_1546_nnz_count_1688, glam_args)
                    _active_1546 = glam_release!(_active_1546, glam_args)
                    _active_1546 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_1564_alt_1698, 0), ))
                    __active_1546_nnz_count_1688 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_1546_nnz_count_1688_local_8077 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_nnz_count_1688, ) = kernel_a9418ad21fa44d579ad90341186f4714(__D_new_new_1564_alt_1698, _D_prev_1545, D, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _G_stored_1706, _G_stored_1715, G, _active_1546, __active_1546_nnz_count_1688, ___active_1546_nnz_count_1688_local_8077, finch_size(__D_new_new_1564_alt_1698, 0))
                    ___active_1546_nnz_count_1688_local_8077 = glam_release!(___active_1546_nnz_count_1688_local_8077, glam_args)
                    __active_1546_use_dense_1689 = glam_release!(__active_1546_use_dense_1689, glam_args)
                    __active_1546_stored_1694 = glam_nnz(_active_1546, __active_1546_nnz_count_1688, 0)
                    __active_1546_size_1695 = glam_size(_active_1546, 0)
                    __active_1546_use_dense_1689 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_1546_to_sparse_1696 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_to_sparse_1696, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_633cb5c20b1e4288aaf91d0bd5548e9a(__active_1546_stored_1694, __active_1546_size_1695, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_use_dense_1689, __active_1546_to_sparse_1696)
                    __active_1546_size_1695 = glam_release!(__active_1546_size_1695, glam_args)
                    __active_1546_stored_1694 = glam_release!(__active_1546_stored_1694, glam_args)
                    if __active_1546_to_sparse_1696[]
                        __active_1546_to_sparse_1696 = glam_release!(__active_1546_to_sparse_1696, glam_args)
                        __active_1546_alt_1685 = glam_release!(__active_1546_alt_1685, glam_args)
                        __active_1546_alt_1685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_1546, 0), ))
                        (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_4aa91365af1c45099485940e823ae087(_active_1546, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, D, G, __active_1546_alt_1685, finch_size(_active_1546, 0))
                    else
                        __active_1546_to_sparse_1696 = glam_release!(__active_1546_to_sparse_1696, glam_args)
                    end
                else
                    __active_1546_alt_1685 = glam_release!(__active_1546_alt_1685, glam_args)
                    __active_1546_alt_1685 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_1564_alt_1698, 0), ))
                    (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_883147898699487587976d0e66ad3761(__D_new_new_1564_alt_1698, _D_prev_1545, D, __D_new_new_1564_in_dense_1700, __active_1546_use_dense_1689, _D_new_new_1564, _G_stored_1706, _G_stored_1715, _active_1546, G, __active_1546_alt_1685, finch_size(__D_new_new_1564_alt_1698, 0))
                end
            end
            __active_1546_in_dense_1687 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_in_dense_1687, __active_1546_use_dense_1689, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, ) = kernel_395fb923a3e34231a8daff734b1d6515(__active_1546_use_dense_1689, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, D, G, __active_1546_in_dense_1687)
            if __active_1546_use_dense_1689[]
                __active_1546_use_dense_1689 = glam_release!(__active_1546_use_dense_1689, glam_args)
                _changed_1565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_1565_local_8212 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, _changed_1565, D, G, ) = kernel_7a5c951ccdad44778e3ef696a6094dc4(_active_1546, D, _D_prev_1545, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _G_stored_1706, _G_stored_1715, G, _changed_1565, __changed_1565_local_8212, finch_size(_active_1546, 0))
                __changed_1565_local_8212 = glam_release!(__changed_1565_local_8212, glam_args)
            else
                __active_1546_use_dense_1689 = glam_release!(__active_1546_use_dense_1689, glam_args)
                _changed_1565 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_1565_local_8249 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_alt_1685, __active_1546_in_dense_1687, _D_new_new_1564, _D_prev_1545, _G_stored_1706, _G_stored_1715, _active_1546, _changed_1565, D, G, ) = kernel_fd59e8be1d704a48b6f83df814211741(__active_1546_alt_1685, D, _D_prev_1545, __D_new_new_1564_alt_1698, __D_new_new_1564_in_dense_1700, __active_1546_in_dense_1687, _D_new_new_1564, _G_stored_1706, _G_stored_1715, _active_1546, G, _changed_1565, __changed_1565_local_8249, finch_size(__active_1546_alt_1685, 0))
                __changed_1565_local_8249 = glam_release!(__changed_1565_local_8249, glam_args)
            end
        end
        _changed_1565 = glam_release!(_changed_1565, glam_args)
        __active_1546_in_alt_1697 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_1564_in_dense_1700, __active_1546_in_alt_1697, D, ) = kernel_e83fb34c71644a07810550b26916deab(__active_1546_in_dense_1687, __D_new_new_1564_in_dense_1700, D, __active_1546_in_alt_1697)
        __D_new_new_1564_alt_1698 = glam_release!(__D_new_new_1564_alt_1698, glam_args)
        __D_new_new_1564_nnz_count_1701 = glam_release!(__D_new_new_1564_nnz_count_1701, glam_args)
        __active_1546_alt_1685 = glam_release!(__active_1546_alt_1685, glam_args)
        __active_1546_in_dense_1687 = glam_release!(__active_1546_in_dense_1687, glam_args)
        __active_1546_nnz_count_1688 = glam_release!(__active_1546_nnz_count_1688, glam_args)
        _D_new_new_1564 = glam_release!(_D_new_new_1564, glam_args)
        _D_prev_1545 = glam_release!(_D_prev_1545, glam_args)
        _G_stored_1706 = glam_release!(_G_stored_1706, glam_args)
        _G_stored_1715 = glam_release!(_G_stored_1715, glam_args)
        _active_1546 = glam_release!(_active_1546, glam_args)
        if __active_1546_in_alt_1697[]
            __active_1546_in_alt_1697 = glam_release!(__active_1546_in_alt_1697, glam_args)
        else
            __active_1546_in_alt_1697 = glam_release!(__active_1546_in_alt_1697, glam_args)
        end
        __D_new_new_1564_in_alt_1720 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_1564_in_alt_1720, D, ) = kernel_019300dc61a5462185d7dd001d854613(__D_new_new_1564_in_dense_1700, D, __D_new_new_1564_in_alt_1720)
        __D_new_new_1564_in_dense_1700 = glam_release!(__D_new_new_1564_in_dense_1700, glam_args)
        if __D_new_new_1564_in_alt_1720[]
            __D_new_new_1564_in_alt_1720 = glam_release!(__D_new_new_1564_in_alt_1720, glam_args)
        else
            __D_new_new_1564_in_alt_1720 = glam_release!(__D_new_new_1564_in_alt_1720, glam_args)
        end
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
