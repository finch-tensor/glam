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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#22349 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#22349_local#22579 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#22350, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_c531b8d993ae4fd9a1845839a11c3cd7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v2 .= Inf
        for v12 = 1:v6
            for v13 = 1:v7
                v2[v13,v12] <<Finch.initwrite(Inf)>>= ifelse(v0[v13,v12],0.0,Inf)
            end
        end
        v5 .= true
        for v14 = 1:v8
            for v15 = 1:v9
                v5[] &= (0 <= v1[v15,v14])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#22318_local#22596 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#22317, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_73592586c6b94fbfb689a719bc0175f6(v0,v1,v2,v3,v4,v5,v6)
        v2[] := 2.0
        v4 .= Inf
        for v9 = 1:v5
            for v10 = 1:v6
                v4[] <<min>>= v0[v10,v9]
            end
        end
        v3 .= Inf
        v3[] := v4[]
        return v2,v3,v0,v1
    end
end)

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22320 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22321 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#22328 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#22348 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#22317_local#22625 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#22328_local#22628 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#22319, #condition#22348, #delta#22317, #init_arg#22320, #init_arg#22321, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{true, Bool}(true)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_2c1bdc5a6ce64f609d70db794378252b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= 0.0
        v9[] := v1[]
        v10 .= true
        for v17 = 1:v11
            for v18 = 1:v12
                let v19 = v0[v18,v17]
                    v10[] &= Finch.or(isequal(v19,Inf),!((v9[] <= v19)))
                end
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v10[]
        return v2,v8,v1,v3,v4,v5,v6,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22330 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22336 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22319, #D_reached#22333, #bucket#22329, #condition#22336, #delta#22317, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_44ec79d53ed845e6a1059804fec40de3(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#22351 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#22333_alt#22391, ##active#22364_alt#22408, #active#22364, #bucket#22329, #changed#22351, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_13816b722a454145b98f6c551ffb0855(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v1,v10,v2,v9,v8,v0,v6,v7
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#22351 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_nnz_count#22395 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#22331_local#22787 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22332_local#22790 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#22351_local#22793 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#22333_nnz_count#22395_local#22796 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_in_dense#22394, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_reached#22333, #active#22364, #bucket#22329, #changed#22351, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G, ##D_reached#22333_nnz_count#22395
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_5969b189f50b435c8ce8a99f2bcc2111(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v37 = 1:v21
            for v38 = 1:v22
                let v39 = v0[v38,v37]
                    v10[v38,v37] <<Finch.initwrite(Inf)>>= v39
                    v11[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v39 >= v17[]),(v39 < v18[])),v39,Inf)
                end
            end
        end
        v12 .= Inf
        for v40 = 1:v21
            for v41 = 1:v22
                let v42 = v11[v41,v40]
                    if !isequal(v42,Inf)
                        for v43 = 1:v22
                            v12[v43,v40] <<min>>= (v42 + v3[v43,v41])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v44 = 1:v21
            for v45 = 1:v22
                let v46 = v12[v45,v44]
                    v20[] += !isequal(v46,Inf)
                    v0[v45,v44] <<min>>= v46
                end
            end
        end
        v19 .= false
        for v47 = 1:v21
            for v48 = 1:v22
                v19[] |= !isequal(v0[v48,v47],v10[v48,v47])
            end
        end
        v14[] := true
        v15[] := true
        v13 .= false
        v13[] := v19[]
        v16 .= 0
        v16[] := v20[]
        return v11,v4,v14,v5,v15,v12,v6,v7,v13,v8,v2,v1,v9,v0,v3,v16
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#22331_local#22893 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22332_local#22896 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_4e717332575f47a9b9eaade32cf31745(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v12 .= Inf
        v13 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                let v36 = v0[v35,v34]
                    v12[v35,v34] <<Finch.initwrite(Inf)>>= v36
                    v13[v35,v34] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v36 >= v14[]),(v36 < v15[])),v36,Inf)
                end
            end
        end
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v1,v10,v0,v11
    end
end)

# block kernel 7
# arguments: ###active#22364_alt#22408_size#22416 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22364_alt#22408_size#22417 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22364_size#22414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22364_size#22415 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_est#22418 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22364_use_dense#22413 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_use_dense#22413, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e81aec40ad3d43b1b08d9d9305fa8234(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((v0[] * v1[]),(v2[] * v3[]))
        v19[] := (v18[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 8
# arguments: ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22364_nnz_count#22412 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22364_nnz_count#22412_local#23039 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G, ##active#22364_nnz_count#22412
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_71848c12a85f4c97b91fe3a309c1cda3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0
        for v34 = 1:v16
            for v35 = 1:v17
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        v13[v35,v34] := !isequal(v37,v36)
                        v15[] += !isequal(!isequal(v37,v36),false)
                    end
                end
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v0,v2,v3,v1,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

# block kernel 9
# arguments: ##active#22364_stored#22419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22364_stored#22420 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22364_size#22421 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22364_size#22422 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_use_dense#22413 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_to_sparse#22423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_to_sparse#22423, ##active#22364_use_dense#22413, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_618e1c3a5e8248dfa86efa6d16a08eee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v5,v6,v19,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 10
# arguments: #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_use_dense#22413 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_use_dense#22413, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f15b592da4fc45f8acafb4233a033a2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v0[v34,v33]
                    if !isequal(v35,false)
                        v14[v34,v33] <<Finch.initwrite(false)>>= v35
                    end
                end
            end
        end
        return v1,v2,v14,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 11
# arguments: ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_use_dense#22413 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_use_dense#22413, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_8a24adb2ce5a4dab96e2b88158b64d4d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= false
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v1[v34,v33]
                    let v36 = v0[v34,v33]
                        if !isequal(!isequal(v36,v35),false)
                            v14[v34,v33] <<Finch.initwrite(false)>>= !isequal(v36,v35)
                        end
                    end
                end
            end
        end
        return v0,v2,v14,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 12
# arguments: ##active#22364_use_dense#22413 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_dense#22411, ##active#22364_use_dense#22413, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_07d24115c4bf4899951850b35a5208a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v15,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_63cb64a0de5148f98efc16aa2fdfbbce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v33 = 1:v15
            for v34 = 1:v16
                if v0[v34,v33]
                    v2[v34,v33] := v1[v34,v33]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: ###D_reached#22333_alt#22391_size#22399 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22333_alt#22391_size#22400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22397 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_est#22401 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_816f5b06ad3544df92891a2512ceaabb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v20,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 15
# arguments: #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_nnz_count#22395 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22333_nnz_count#22395_local#23513 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G, ##D_reached#22333_nnz_count#22395
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_dc2cef1b801141da9e9e9880c0032058(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v14 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v1[v36,v35]
                    let v38 = v0[v36,v35]
                        if !isequal(v38,false)
                            if !isequal(v37,Inf)
                                for v39 = 1:v22
                                    v14[v39,v35] <<min>>= (ifelse(v38,0,Inf) + v37 + v2[v39,v36])
                                end
                            end
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v40 = 1:v17
            for v41 = 1:v22
                v16[] += !isequal(v14[v41,v40],Inf)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v5,v6,v7,v14,v0,v8,v9,v10,v11,v12,v13,v2,v15
    end
end)

# block kernel 16
# arguments: ##D_reached#22333_stored#22402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_stored#22403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_size#22404 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22405 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_to_sparse#22406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_to_sparse#22406, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_753bda571912478394fc8b65e5b05dc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v5,v19,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 17
# arguments: #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_4d185fd149124a7383dc91e39b8db0ec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                let v33 = v0[v32,v31]
                    if !isequal(v33,Inf)
                        v14[v32,v31] <<Finch.initwrite(Inf)>>= v33
                    end
                end
            end
        end
        return v1,v14,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 18
# arguments: #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_86c6f78e246548faa4a60db7c146babb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,false)
                            if !isequal(v36,Inf)
                                for v38 = 1:v21
                                    let v39 = v2[v38,v35]
                                        if !isequal((ifelse(v37,0,Inf) + v36 + v39),Inf)
                                            v15[v38,v34] <<min>>= (ifelse(v37,0,Inf) + v36 + v39)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v15,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v2
    end
end)

# block kernel 19
# arguments: ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_44506b6515ee4f84a9943c6f196abae2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v33 = 1:v15
            for v34 = 1:v16
                if v0[v34,v33]
                    v2[v34,v33] := v1[v34,v33]
                end
            end
        end
        return v2,v3,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 20
# arguments: ###D_reached#22333_alt#22391_size#22399 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22333_alt#22391_size#22400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22397 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_est#22401 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_bucket#22319, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
# reuses kernel_816f5b06ad3544df92891a2512ceaabb

# block kernel 21
# arguments: ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_nnz_count#22395 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22333_nnz_count#22395_local#23788 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G, ##D_reached#22333_nnz_count#22395
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_6105693280c3434ba56660c614c39155(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v14 .= Inf
        for v35 = 1:v17
            for v36 = 1:v18
                let v37 = v1[v36,v35]
                    let v38 = v0[v36,v35]
                        if !isequal(v38,false)
                            if !isequal(v37,Inf)
                                for v39 = 1:v22
                                    v14[v39,v35] <<min>>= (ifelse(v38,0,Inf) + v37 + v2[v39,v36])
                                end
                            end
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v40 = 1:v17
            for v41 = 1:v22
                v16[] += !isequal(v14[v41,v40],Inf)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v0,v5,v6,v14,v7,v8,v9,v10,v11,v12,v13,v2,v15
    end
end)

# block kernel 22
# arguments: ##D_reached#22333_stored#22402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_stored#22403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_size#22404 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22333_size#22405 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_to_sparse#22406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_to_sparse#22406, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
# reuses kernel_753bda571912478394fc8b65e5b05dc2

# block kernel 23
# arguments: #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
# reuses kernel_4d185fd149124a7383dc91e39b8db0ec

# block kernel 24
# arguments: ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_16ad849ebcff4cb0bf928fa21b85b241(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v21)
        v15 .= Inf
        for v34 = 1:v16
            for v35 = 1:v17
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,false)
                            if !isequal(v36,Inf)
                                for v38 = 1:v21
                                    let v39 = v2[v38,v35]
                                        if !isequal((ifelse(v37,0,Inf) + v36 + v39),Inf)
                                            v15[v38,v34] <<min>>= (ifelse(v37,0,Inf) + v36 + v39)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v15,v4,v0,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

# block kernel 25
# arguments: ##D_reached#22333_use_dense#22396 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_in_dense#22394, ##D_reached#22333_use_dense#22396, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f00632c8554e44249d8fdd3beeb9db90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v15,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_in_dense#22394, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_cb9b4bfca7e24e839b782b7b4dcd3e25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] <<min>>= v1[v32,v31]
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_in_dense#22394, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_prev#22352, #D_reached#22333, #active#22364, #bucket#22329, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_0b7116b197094c71ab078e4d4b85b0e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v31 = 1:v15
            for v32 = 1:v16
                v0[v32,v31] <<min>>= v1[v32,v31]
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22352 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22363 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#22333 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22332 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22331 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22351 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#22351_local#24094 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#22319_prev#22363, ##D_reached#22333_alt#22391, ##D_reached#22333_in_dense#22394, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #D_reached#22333, #active#22364, #bucket#22329, #changed#22351, #delta#22317, #hi#22332, #lo#22331, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_bf7eb1162cc94f998eb90fa4af7f1b61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v33 = 1:v17
            for v34 = 1:v18
                v16[] |= !isequal(v0[v34,v33],v1[v34,v33])
            end
        end
        v15 .= false
        v15[] := v16[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 29
# arguments: ##D_reached#22333_in_dense#22394 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22333_in_alt#22407 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#22333_alt#22391, ##D_reached#22333_in_alt#22407, ##active#22364_alt#22408, ##active#22364_in_dense#22411, #active#22364, #bucket#22329, #delta#22317, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cce65760398249218536cd31ae37c6c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 30
# arguments: ##active#22364_in_dense#22411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_in_alt#22424 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#22333_alt#22391, ##active#22364_alt#22408, ##active#22364_in_alt#22424, #active#22364, #bucket#22329, #delta#22317, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_31eed2d80cab4f38a8b9917dcfec5984(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 31
# arguments: ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22364_nnz_count#22412 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22364_nnz_count#22412_local#24157 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_reached#22333_alt#22391, ##active#22364_alt#22408, #active#22364, #bucket#22329, #delta#22317, #start#22318, D, G, ##active#22364_nnz_count#22412
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cd5ca4d3864341c9bda56ac57b8cfde9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7 .= false
        v9 .= 0
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v0[v21,v20]
                    v7[v21,v20] <<Finch.initwrite(false)>>= v22
                    v9[] += !isequal(v22,false)
                end
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v1,v0,v7,v2,v3,v4,v5,v6,v8
    end
end)

# block kernel 32
# arguments: #bucket#22329 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22333_alt#22391 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22364_alt#22408 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#22364 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#22330 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22336 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#22329_local#22831 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#22318_local#22834 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#22317_local#22837 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#22330_local#22840 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_reached#22333_alt#22391, ##active#22364_alt#22408, #active#22364, #bucket#22329, #condition#22336, #delta#22317, #start#22318, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_cc5998e72d4241c3ada40ab1a668cad2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v10 .= 0
        v10[] := v0[]
        v11 .= Inf
        v11[] := v2[]
        v12 .= 0.0
        v12[] := v3[]
        v10[] += 1
        v13 .= 0
        for v24 = 1:v14
            for v25 = 1:v15
                let v26 = v1[v25,v24]
                    v13[] += Finch.and((v26 >= (v11[] + (v10[] * v12[]))),!isequal(v26,Inf))
                end
            end
        end
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v13[] > 0)
        v0 .= 0
        v0[] := v10[]
        return v4,v5,v6,v0,v9,v3,v2,v1,v7
    end
end)

# block kernel 33
# arguments: #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22320 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22321 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#22317_local#22663 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#22319, #G_H#22325, #G_L#22322, #delta#22317, #init_arg#22320, #init_arg#22321, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_3f5f8456a4774e63bbd6a35c335f454c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= 0.0
        v9[] := v0[]
        v7 .= Inf
        v8 .= Inf
        for v20 = 1:v10
            for v21 = 1:v11
                let v22 = v1[v21,v20]
                    if !isequal(ifelse(!((v9[] <= v22)),v22,Inf),Inf)
                        v7[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!((v9[] <= v22)),v22,Inf)
                    end
                    if !isequal(ifelse((v9[] <= v22),v22,Inf),Inf)
                        v8[v21,v20] <<Finch.initwrite(Inf)>>= ifelse((v9[] <= v22),v22,Inf)
                    end
                end
            end
        end
        return v2,v8,v7,v0,v3,v4,v5,v6
    end
end)

# block kernel 34
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#22338 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22347 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #condition#22347, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2a7cfc76b0644358fbdd642faf341d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

# block kernel 35
# arguments: #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7a136c27f5ee41e78376cd760ee21ae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#22339_local#24256 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22340_local#24259 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#22319, #D_prev#22356, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_5b08e41ac1444fe994c5447d8281febe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v0[v23,v22]
                    v8[v23,v22] <<Finch.initwrite(Inf)>>= v24
                    v9[v23,v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v24 >= v10[]),(v24 < v11[])),v24,Inf)
                end
            end
        end
        return v9,v8,v3,v4,v5,v6,v2,v1,v7,v0
    end
end)

# block kernel 37
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22379 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22380 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, #D_bucket#22319, #D_prev#22356, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #hi#22340, #init_arg#22379, #init_arg#22380, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_b6af492fb90542109abcdff6da55ab86(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                v12[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v12,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 38
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#22355_local#24357 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#22341_nnz_count#22429_local#24360 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0c91bdb3418a44cba7520954824f3cca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v12 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        for v36 = 1:v20
                            v12[v36,v33] <<min>>= (v35 + v1[v36,v34])
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v20
                let v39 = v12[v38,v37]
                    v16[] += !isequal(v39,Inf)
                    v2[v38,v37] <<min>>= v39
                end
            end
        end
        v15 .= false
        for v40 = 1:v17
            for v41 = 1:v20
                v15[] |= !isequal(v2[v41,v40],v3[v41,v40])
            end
        end
        v13 .= false
        v13[] := v15[]
        v14 .= 0
        v14[] := v16[]
        return v4,v0,v12,v5,v1,v6,v7,v13,v8,v9,v10,v11,v2,v14
    end
end)

# block kernel 39
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c5262ee55134fd9ac04f4a19ad5f3b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 40
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_271815e8f2ea42179d93e58d499a73cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#22339_local#24515 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22340_local#24518 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5c15f17d3a41447e8191cbf1cf6259c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= 0.0
        v15[] := v1[]
        v16 .= 0.0
        v16[] := v2[]
        v13 .= Inf
        v14 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v0[v38,v37]
                    v13[v38,v37] <<Finch.initwrite(Inf)>>= v39
                    v14[v38,v37] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v39 >= v15[]),(v39 < v16[])),v39,Inf)
                end
            end
        end
        return v3,v4,v5,v14,v13,v6,v7,v8,v9,v10,v11,v2,v1,v12,v0
    end
end)

# block kernel 42
# arguments: ###active#22366_alt#22442_size#22450 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22366_alt#22442_size#22451 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22448 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22449 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_est#22452 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_use_dense#22447 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_use_dense#22447, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d8296a11f42348fab7766b73402184dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v20,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 43
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22366_nnz_count#22446 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22366_nnz_count#22446_local#24673 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##active#22366_nnz_count#22446
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3789e5eb6dd74624b64085479387caa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        v14[v38,v37] := !isequal(v40,v39)
                        v16[] += !isequal(!isequal(v40,v39),false)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v0,v2,v3,v1,v4,v5,v6,v7,v14,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 44
# arguments: ##active#22366_stored#22453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22366_stored#22454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22366_size#22455 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22456 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22447 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_to_sparse#22457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_to_sparse#22457, ##active#22366_use_dense#22447, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_10eed507cc2245918c94ee18e85ecf69(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v20,v19,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 45
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22447 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_use_dense#22447, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_78420cb1801e43da82bc07e37088b81e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v36 = 1:v16
            for v37 = 1:v17
                let v38 = v0[v37,v36]
                    if !isequal(v38,false)
                        v15[v37,v36] <<Finch.initwrite(false)>>= v38
                    end
                end
            end
        end
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22447 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_use_dense#22447, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_2958cecd022a4f7cb2bc164c375a4517(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v36 = 1:v16
            for v37 = 1:v17
                let v38 = v1[v37,v36]
                    let v39 = v0[v37,v36]
                        if !isequal(!isequal(v39,v38),false)
                            v15[v37,v36] <<Finch.initwrite(false)>>= !isequal(v39,v38)
                        end
                    end
                end
            end
        end
        return v0,v2,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: ##active#22366_use_dense#22447 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_in_dense#22445, ##active#22366_use_dense#22447, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e2724af915a44b182ba198e9795c7b3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_f2774ba1f8e2420b923d591d89de6031(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v36 = 1:v16
            for v37 = 1:v17
                if v0[v37,v36]
                    v2[v37,v36] := v1[v37,v36]
                end
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ###D_reached#22341_alt#22425_size#22433 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_alt#22425_size#22434 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_est#22435 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d14ee4ffe61d4033892a149d5f3189ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v21,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 50
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_nnz_count#22429_local#25187 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_c9e0cfee42904e758cfcb819a51e2bcb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23)
        v15 .= Inf
        for v38 = 1:v18
            for v39 = 1:v19
                let v40 = v1[v39,v38]
                    let v41 = v0[v39,v38]
                        if !isequal(v41,false)
                            if !isequal(v40,Inf)
                                for v42 = 1:v23
                                    v15[v42,v38] <<min>>= (ifelse(v41,0,Inf) + v40 + v2[v42,v39])
                                end
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v43 = 1:v18
            for v44 = 1:v23
                v17[] += !isequal(v15[v44,v43],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v1,v7,v15,v8,v2,v0,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 51
# arguments: ##D_reached#22341_stored#22436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_stored#22437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_size#22438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22439 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_to_sparse#22440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_to_sparse#22440, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b1e9e4519b7a4de8b67ab536623d0a6a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v21,v20,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 52
# arguments: #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a3cfc8596c76461a899217d2f8ca4dbb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v0[v38,v37]
                    if !isequal(v39,Inf)
                        v16[v38,v37] <<Finch.initwrite(Inf)>>= v39
                    end
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_a1c4f2841d5f4d019fcadb6126ef529b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        if !isequal(v40,false)
                            if !isequal(v39,Inf)
                                for v41 = 1:v22
                                    let v42 = v2[v41,v38]
                                        if !isequal((ifelse(v40,0,Inf) + v39 + v42),Inf)
                                            v16[v41,v37] <<min>>= (ifelse(v40,0,Inf) + v39 + v42)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v16,v4,v5,v6,v1,v7,v8,v9,v2,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9360214de74e4474bbaa81d51c765045(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v36 = 1:v16
            for v37 = 1:v17
                if v0[v37,v36]
                    v2[v37,v36] := v1[v37,v36]
                end
            end
        end
        return v2,v3,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 55
# arguments: ###D_reached#22341_alt#22425_size#22433 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_alt#22425_size#22434 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22431 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22432 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_est#22435 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_d14ee4ffe61d4033892a149d5f3189ff

# block kernel 56
# arguments: ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_nnz_count#22429_local#25490 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_20f506ed46854574851ef459a7a7b16d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23)
        v15 .= Inf
        for v38 = 1:v18
            for v39 = 1:v19
                let v40 = v1[v39,v38]
                    let v41 = v0[v39,v38]
                        if !isequal(v41,false)
                            if !isequal(v40,Inf)
                                for v42 = 1:v23
                                    v15[v42,v38] <<min>>= (ifelse(v41,0,Inf) + v40 + v2[v42,v39])
                                end
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v43 = 1:v18
            for v44 = 1:v23
                v17[] += !isequal(v15[v44,v43],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v0,v5,v1,v6,v15,v7,v2,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 57
# arguments: ##D_reached#22341_stored#22436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_stored#22437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_size#22438 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22439 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_to_sparse#22440 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_to_sparse#22440, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_b1e9e4519b7a4de8b67ab536623d0a6a

# block kernel 58
# arguments: #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_a3cfc8596c76461a899217d2f8ca4dbb

# block kernel 59
# arguments: ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_8e5e80994c7a48ac973cc57f1a9ad23f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v16 .= Inf
        for v37 = 1:v17
            for v38 = 1:v18
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        if !isequal(v40,false)
                            if !isequal(v39,Inf)
                                for v41 = 1:v22
                                    let v42 = v2[v41,v38]
                                        if !isequal((ifelse(v40,0,Inf) + v39 + v42),Inf)
                                            v16[v41,v37] <<min>>= (ifelse(v40,0,Inf) + v39 + v42)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v16,v4,v0,v5,v1,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 60
# arguments: ##D_reached#22341_use_dense#22430 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, ##D_reached#22341_use_dense#22430, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_19d8e8ab0a2646079591b3a576c558db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_91617ecccc63439cab1107737a3a7476(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v37 = 1:v17
            for v38 = 1:v18
                v0[v38,v37] <<min>>= v1[v38,v37]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 62
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_b0646ae9f04f4cb08abf1be2766f0e66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v37 = 1:v17
            for v38 = 1:v18
                v0[v38,v37] <<min>>= v1[v38,v37]
            end
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22442 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#22355_local#25840 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#22319_prev#22365, ##D_reached#22341_alt#22425, ##D_reached#22341_in_dense#22428, ##active#22366_alt#22442, ##active#22366_in_dense#22445, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #active#22366, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_cee9129b4f5843e1af685686a5d910be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v18 .= false
        for v39 = 1:v19
            for v40 = 1:v20
                v18[] |= !isequal(v0[v40,v39],v1[v40,v39])
            end
        end
        v17 .= false
        v17[] := v18[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v13,v14,v15,v16,v0
    end
end)

# block kernel 64
# arguments: ##D_reached#22341_in_dense#22428 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_alt#22441 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#22341_alt#22425, ##D_reached#22341_in_alt#22441, ##active#22366_in_dense#22445, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28c2f88d42064e47bfeda4d513910c20(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 65
# arguments: ##D_reached#22341_alt#22425 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_nnz_count#22429_local#25879 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#22366_in_dense#22445, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_af6ba9765cee47f491c7d7bc653808a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v24 = 1:v12
            for v25 = 1:v13
                let v26 = v0[v25,v24]
                    v9[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    v11[] += !isequal(v26,Inf)
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 66
# arguments: ##active#22366_in_dense#22445 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_alt#22458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22366_in_alt#22458, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_14d46bef9ad1464f858b90990b3f0e84(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 67
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#22383 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22384 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, #D_bucket#22319, #D_reached#22341, #G_H#22325, #G_L#22322, #bucket#22337, #delta#22317, #init_arg#22383, #init_arg#22384, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_6c26c58e8a3b432fb63dbeac7eefe7a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= Inf
        for v23 = 1:v11
            for v24 = 1:v12
                v10[v24,v23] <<Finch.initwrite(Inf)>>= v0[v24,v23]
            end
        end
        return v10,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 68
# arguments: #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#22383 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22384 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#22338 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_nnz_count#22495 :: FiberTensorFType(ElementLevelFType(fv=0)), ##bucket#22337_local#26005 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#22318_local#26008 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#22317_local#26011 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#22338_local#26014 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ###D_reached_heavy#22344_nnz_count#22495_local#26017 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, #D_bucket#22319, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22368, #bucket#22337, #condition#22347, #delta#22317, #init_arg#22383, #init_arg#22384, #start#22318, D, ##D_reached_heavy#22344_nnz_count#22495
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_cb0705f010d8485db92d89ccc3b41ec9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v24)
        v16 .= 0
        v16[] := v3[]
        v17 .= Inf
        v17[] := v4[]
        v18 .= 0.0
        v18[] := v5[]
        v12 .= Inf
        for v37 = 1:v21
            for v38 = 1:v22
                let v39 = v0[v38,v37]
                    if !isequal(v39,Inf)
                        for v40 = 1:v24
                            v12[v40,v37] <<min>>= (v39 + v1[v40,v38])
                        end
                    end
                end
            end
        end
        v20 .= 0
        for v41 = 1:v21
            for v42 = 1:v24
                let v43 = v12[v42,v41]
                    v20[] += !isequal(v43,Inf)
                    v2[v42,v41] <<min>>= v43
                end
            end
        end
        v16[] += 1
        v19 .= 0
        for v44 = 1:v21
            for v45 = 1:v24
                let v46 = v2[v45,v44]
                    v19[] += Finch.and((v46 >= (v17[] + (v16[] * v18[]))),!isequal(v46,Inf))
                end
            end
        end
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= (v19[] > 0)
        v3 .= 0
        v3[] := v16[]
        v15 .= 0
        v15[] := v20[]
        return v6,v0,v7,v12,v1,v8,v9,v3,v14,v5,v10,v11,v4,v2,v15
    end
end)

# block kernel 69
# arguments: ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, #D_bucket#22319, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #condition#22347, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_20d3b87279574145b6d160e24bdf8ddd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 70
# arguments: ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #condition#22347, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_095c7b6fdeb64b22ad065f82f7aeda9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 71
# arguments: #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3bf3594a35b149959c8c8006fd254b5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (v0[] + (v1[] * v2[]))
        v16[] := (v0[] + ((v1[] + 1) * v2[]))
        v17[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v17,v2,v16,v15,v0,v14
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#22339_local#26289 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22340_local#26292 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#22355_local#26295 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#22341_nnz_count#22429_local#26298 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_dense#22462, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
        v29 = 1
    Finch.@finch_kernel function kernel_59ef2510a3814a1b8de3f8f5c3c6a469(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28,v29)
        v24 .= 0.0
        v24[] := v1[]
        v25 .= 0.0
        v25[] := v2[]
        v16 .= Inf
        v17 .= Inf
        for v58 = 1:v28
            for v59 = 1:v29
                let v60 = v0[v59,v58]
                    v16[v59,v58] <<Finch.initwrite(Inf)>>= v60
                    v17[v59,v58] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v60 >= v24[]),(v60 < v25[])),v60,Inf)
                end
            end
        end
        v18 .= Inf
        v19 .= Inf
        for v61 = 1:v28
            for v62 = 1:v29
                let v63 = v17[v62,v61]
                    v18[v62,v61] <<Finch.initwrite(Inf)>>= v63
                    if !isequal(v63,Inf)
                        for v64 = 1:v29
                            v19[v64,v61] <<min>>= (v63 + v3[v64,v62])
                        end
                    end
                end
            end
        end
        v27 .= 0
        for v65 = 1:v28
            for v66 = 1:v29
                let v67 = v19[v66,v65]
                    v27[] += !isequal(v67,Inf)
                    v0[v66,v65] <<min>>= v67
                end
            end
        end
        v26 .= false
        for v68 = 1:v28
            for v69 = 1:v29
                v26[] |= !isequal(v0[v69,v68],v16[v69,v68])
            end
        end
        v21[] := true
        v22[] := true
        v20 .= false
        v20[] := v26[]
        v23 .= 0
        v23[] := v27[]
        return v18,v4,v5,v21,v6,v7,v22,v8,v17,v19,v9,v10,v3,v11,v12,v13,v20,v14,v2,v1,v15,v0,v23
    end
end)

# block kernel 73
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#22339_local#26375 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#22340_local#26378 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_8d5a3ee8634d470bab01ae722d0699f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v20 .= 0.0
        v20[] := v1[]
        v21 .= 0.0
        v21[] := v2[]
        v18 .= Inf
        v19 .= Inf
        for v52 = 1:v22
            for v53 = 1:v23
                let v54 = v0[v53,v52]
                    v18[v53,v52] <<Finch.initwrite(Inf)>>= v54
                    v19[v53,v52] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v54 >= v20[]),(v54 < v21[])),v54,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v2,v1,v17,v0
    end
end)

# block kernel 74
# arguments: ###active#22366_alt#22475_size#22482 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22366_alt#22475_size#22483 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22480 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_est#22484 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_use_dense#22479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_use_dense#22479, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d6e80cd8fe6a48e4b59dc49e6b5ab5c6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := min((v0[] * v1[]),(v2[] * v3[]))
        v25[] := (v24[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v25,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 75
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22366_nnz_count#22446 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22366_nnz_count#22446_local#26597 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##active#22366_nnz_count#22446
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_6bbcf0d57d84420d988bd860b74c4e7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= 0
        for v52 = 1:v22
            for v53 = 1:v23
                let v54 = v1[v53,v52]
                    let v55 = v0[v53,v52]
                        v19[v53,v52] := !isequal(v55,v54)
                        v21[] += !isequal(!isequal(v55,v54),false)
                    end
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v0,v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v19,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

# block kernel 76
# arguments: ##active#22366_stored#22485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22366_stored#22486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22366_size#22487 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22366_size#22488 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_to_sparse#22489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_to_sparse#22489, ##active#22366_use_dense#22479, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v23 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cef88f485c5041f39e51a74080448a41(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v24[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v25 .= false
        v25[] <<Finch.initwrite(false)>>= !(v24[])
        return v4,v5,v6,v7,v8,v25,v24,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23
    end
end)

# block kernel 77
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_use_dense#22479, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_e21450ef237d45f0b0f772060cf86c2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= false
        for v51 = 1:v21
            for v52 = 1:v22
                let v53 = v0[v52,v51]
                    if !isequal(v53,false)
                        v20[v52,v51] <<Finch.initwrite(false)>>= v53
                    end
                end
            end
        end
        return v1,v2,v3,v4,v20,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 78
# arguments: ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_use_dense#22479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_use_dense#22479, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_7b0b241116c74842b6a571b66b0a0870(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= false
        for v51 = 1:v21
            for v52 = 1:v22
                let v53 = v1[v52,v51]
                    let v54 = v0[v52,v51]
                        if !isequal(!isequal(v54,v53),false)
                            v20[v52,v51] <<Finch.initwrite(false)>>= !isequal(v54,v53)
                        end
                    end
                end
            end
        end
        return v0,v2,v3,v4,v20,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 79
# arguments: ##active#22366_use_dense#22479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22366_use_dense#22479, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b9378d72d0814ee3a92c2d35345271bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 80
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_4b26e46c63824eae995b2c9139bc596c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v51 = 1:v21
            for v52 = 1:v22
                if v0[v52,v51]
                    v2[v52,v51] := v1[v52,v51]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 81
# arguments: ###D_reached#22341_alt#22459_size#22466 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_alt#22459_size#22467 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22464 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_est#22468 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4ea7edacf3184c3b9d18e8995d113dfe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := min((v0[] * v1[]),(v2[] * v3[]))
        v26[] := (v25[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v26,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 82
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_nnz_count#22429_local#27291 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_9de9ba766d584f3e897bb39244fd0446(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28)
        v20 .= Inf
        for v53 = 1:v23
            for v54 = 1:v24
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        if !isequal(v56,false)
                            if !isequal(v55,Inf)
                                for v57 = 1:v28
                                    v20[v57,v53] <<min>>= (ifelse(v56,0,Inf) + v55 + v2[v57,v54])
                                end
                            end
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v58 = 1:v23
            for v59 = 1:v28
                v22[] += !isequal(v20[v59,v58],Inf)
            end
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v20,v11,v12,v2,v0,v13,v14,v15,v16,v17,v18,v19,v21
    end
end)

# block kernel 83
# arguments: ##D_reached#22341_stored#22469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_stored#22470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_size#22471 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_to_sparse#22473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_to_sparse#22473, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v24 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v25 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v26 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bff3f673cec3476bb73433ab2f0f658f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26)
        v25[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v26 .= false
        v26[] <<Finch.initwrite(false)>>= !(v25[])
        return v4,v5,v6,v26,v25,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24
    end
end)

# block kernel 84
# arguments: #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_2fcf01b6098f4fffae2b23260f4f8640(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v21 .= Inf
        for v52 = 1:v22
            for v53 = 1:v23
                let v54 = v0[v53,v52]
                    if !isequal(v54,Inf)
                        v21[v53,v52] <<Finch.initwrite(Inf)>>= v54
                    end
                end
            end
        end
        return v1,v2,v21,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 85
# arguments: #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_55b3feaa763942c6a2c8fef35c9cc9a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v27)
        v21 .= Inf
        for v52 = 1:v22
            for v53 = 1:v23
                let v54 = v1[v53,v52]
                    let v55 = v0[v53,v52]
                        if !isequal(v55,false)
                            if !isequal(v54,Inf)
                                for v56 = 1:v27
                                    let v57 = v2[v56,v53]
                                        if !isequal((ifelse(v55,0,Inf) + v54 + v57),Inf)
                                            v21[v56,v52] <<min>>= (ifelse(v55,0,Inf) + v54 + v57)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v21,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v2,v0,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 86
# arguments: ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_09712b71a54e42a887dd7c81576edddc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v51 = 1:v21
            for v52 = 1:v22
                if v0[v52,v51]
                    v2[v52,v51] := v1[v52,v51]
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 87
# arguments: ###D_reached#22341_alt#22459_size#22466 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_alt#22459_size#22467 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22464 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_est#22468 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_4ea7edacf3184c3b9d18e8995d113dfe

# block kernel 88
# arguments: ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_nnz_count#22429 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#22341_nnz_count#22429_local#27694 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D, ##D_reached#22341_nnz_count#22429
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
        v28 = 1
    Finch.@finch_kernel function kernel_ae1a08d6e011485997605efbec3c20f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v28)
        v20 .= Inf
        for v53 = 1:v23
            for v54 = 1:v24
                let v55 = v1[v54,v53]
                    let v56 = v0[v54,v53]
                        if !isequal(v56,false)
                            if !isequal(v55,Inf)
                                for v57 = 1:v28
                                    v20[v57,v53] <<min>>= (ifelse(v56,0,Inf) + v55 + v2[v57,v54])
                                end
                            end
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v58 = 1:v23
            for v59 = 1:v28
                v22[] += !isequal(v20[v59,v58],Inf)
            end
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v0,v7,v8,v1,v9,v20,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v19,v21
    end
end)

# block kernel 89
# arguments: ##D_reached#22341_stored#22469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_stored#22470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#22341_size#22471 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#22341_size#22472 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#22341_to_sparse#22473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_to_sparse#22473, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_bff3f673cec3476bb73433ab2f0f658f

# block kernel 90
# arguments: #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
# reuses kernel_2fcf01b6098f4fffae2b23260f4f8640

# block kernel 91
# arguments: ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v22 = 1
        v23 = 1
        v27 = 1
    Finch.@finch_kernel function kernel_b3199bb2a86a4abb91b3e9dba394398f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v27)
        v21 .= Inf
        for v52 = 1:v22
            for v53 = 1:v23
                let v54 = v1[v53,v52]
                    let v55 = v0[v53,v52]
                        if !isequal(v55,false)
                            if !isequal(v54,Inf)
                                for v56 = 1:v27
                                    let v57 = v2[v56,v53]
                                        if !isequal((ifelse(v55,0,Inf) + v54 + v57),Inf)
                                            v21[v56,v52] <<min>>= (ifelse(v55,0,Inf) + v54 + v57)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v21,v5,v6,v0,v7,v8,v1,v9,v10,v11,v12,v2,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 92
# arguments: ##D_reached#22341_use_dense#22463 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_dense#22462, ##D_reached#22341_use_dense#22463, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fe1f3487e0ee4702acc9d7c0018bba42(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v22,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 93
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_dense#22462, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_11363199411c4ea5a1f0d87ab37d6f14(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        for v52 = 1:v22
            for v53 = 1:v23
                v0[v53,v52] <<min>>= v1[v53,v52]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_dense#22462, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_prev#22356, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_94b2f5862c3441e8a5c29bf7b39cdac0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        for v52 = 1:v22
            for v53 = 1:v23
                v0[v53,v52] <<min>>= v1[v53,v52]
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22356 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22365 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#22341 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#22340 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#22339 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#22355 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#22355_local#28164 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#22319_prev#22365, ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_dense#22462, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_reached#22341, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #changed#22355, #delta#22317, #hi#22340, #lo#22339, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_9b140dc70a2041728116eb6ad93b49fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25)
        v23 .= false
        for v54 = 1:v24
            for v55 = 1:v25
                v23[] |= !isequal(v0[v55,v54],v1[v55,v54])
            end
        end
        v22 .= false
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v18,v19,v20,v21,v0
    end
end)

# block kernel 96
# arguments: ##D_reached#22341_in_dense#22462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_in_alt#22474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached#22341_in_alt#22474, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_dense#22478, ##active#22368_alt#22508, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c96c0e81c150400b979acb2048623e3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 97
# arguments: ##active#22366_in_dense#22478 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_in_alt#22490 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22366_in_alt#22490, ##active#22368_alt#22508, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d0b2e5d2394a4c089657679e89a19118(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 98
# arguments: ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22366_nnz_count#22446 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22366_nnz_count#22446_local#28283 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D, ##active#22366_nnz_count#22446
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_68d85ff95173488ebb66d3ae3eaa296e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= false
        v16 .= 0
        for v41 = 1:v17
            for v42 = 1:v18
                let v43 = v0[v42,v41]
                    v14[v42,v41] <<Finch.initwrite(false)>>= v43
                    v16[] += !isequal(v43,false)
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 99
# arguments: ###active#22368_alt#22508_size#22516 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22368_alt#22508_size#22517 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22368_size#22514 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22368_size#22515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_est#22518 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22368_use_dense#22513 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_use_dense#22513, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_089e88d4ce2f42469ee73df82cd56c5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 100
# arguments: ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22368_nnz_count#22512 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22368_nnz_count#22512_local#28410 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D, ##active#22368_nnz_count#22512
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_5714a7de83f94d24931068f29d3c1d2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0
        for v41 = 1:v17
            for v42 = 1:v18
                let v43 = v1[v42,v41]
                    let v44 = v0[v42,v41]
                        v14[v42,v41] := !isequal(v44,v43)
                        v16[] += !isequal(!isequal(v44,v43),false)
                    end
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v0,v2,v3,v4,v5,v1,v6,v7,v8,v9,v14,v10,v11,v12,v13,v15
    end
end)

# block kernel 101
# arguments: ##active#22368_stored#22519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22368_stored#22520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22368_size#22521 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22368_size#22522 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_use_dense#22513 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_to_sparse#22523 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_to_sparse#22523, ##active#22368_use_dense#22513, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aef878f696ab4772807f6f0b772c71df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 102
# arguments: #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_use_dense#22513 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_use_dense#22513, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3f193ea7022e4fb0ba96d6f654bb4ae2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v40 = 1:v16
            for v41 = 1:v17
                let v42 = v0[v41,v40]
                    if !isequal(v42,false)
                        v15[v41,v40] <<Finch.initwrite(false)>>= v42
                    end
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14
    end
end)

# block kernel 103
# arguments: ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_use_dense#22513 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_use_dense#22513, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ca991f5a63b44c4f8045b224200bc1f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= false
        for v40 = 1:v16
            for v41 = 1:v17
                let v42 = v1[v41,v40]
                    let v43 = v0[v41,v40]
                        if !isequal(!isequal(v43,v42),false)
                            v15[v41,v40] <<Finch.initwrite(false)>>= !isequal(v43,v42)
                        end
                    end
                end
            end
        end
        return v0,v2,v3,v4,v15,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 104
# arguments: ##active#22368_use_dense#22513 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, ##active#22368_use_dense#22513, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4a2fc97456f64eb8801fd1d71285a06c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 105
# arguments: #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_28fe7acfc1ea40dd8125e020ac31458a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v40 = 1:v16
            for v41 = 1:v17
                if v0[v41,v40]
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 106
# arguments: ###D_reached_heavy#22344_alt#22491_size#22499 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#22344_alt#22491_size#22500 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22498 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_est#22501 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_06e6fe378c80427c9a3057135894013d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v21,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 107
# arguments: #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_nnz_count#22495 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#22344_nnz_count#22495_local#28960 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D, ##D_reached_heavy#22344_nnz_count#22495
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_9b13d508f2e34b0995d616d00eda3a85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23)
        v15 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v1[v43,v42]
                    let v45 = v0[v43,v42]
                        if !isequal(v45,false)
                            if !isequal(v44,Inf)
                                for v46 = 1:v23
                                    v15[v46,v42] <<min>>= (ifelse(v45,0,Inf) + v44 + v2[v46,v43])
                                end
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v47 = 1:v18
            for v48 = 1:v23
                v17[] += !isequal(v15[v48,v47],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v7,v8,v1,v15,v2,v9,v10,v0,v11,v12,v13,v14,v16
    end
end)

# block kernel 108
# arguments: ##D_reached_heavy#22344_stored#22502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#22344_stored#22503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#22344_size#22504 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_to_sparse#22506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_to_sparse#22506, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c538bee737db461196c026314d81dc4a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v21,v20,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 109
# arguments: #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_db8bbfbec1f74a59887d415720e389f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v41 = 1:v17
            for v42 = 1:v18
                let v43 = v0[v42,v41]
                    if !isequal(v43,Inf)
                        v16[v42,v41] <<Finch.initwrite(Inf)>>= v43
                    end
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 110
# arguments: #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_82094d5c022440698bec40caab8d773d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v16 .= Inf
        for v41 = 1:v17
            for v42 = 1:v18
                let v43 = v1[v42,v41]
                    let v44 = v0[v42,v41]
                        if !isequal(v44,false)
                            if !isequal(v43,Inf)
                                for v45 = 1:v22
                                    let v46 = v2[v45,v42]
                                        if !isequal((ifelse(v44,0,Inf) + v43 + v46),Inf)
                                            v16[v45,v41] <<min>>= (ifelse(v44,0,Inf) + v43 + v46)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v16,v5,v6,v7,v8,v1,v9,v2,v10,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 111
# arguments: ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_80051b24ed9d4f38bb78a96696f13ec2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v40 = 1:v16
            for v41 = 1:v17
                if v0[v41,v40]
                    v2[v41,v40] := v1[v41,v40]
                end
            end
        end
        return v2,v3,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 112
# arguments: ###D_reached_heavy#22344_alt#22491_size#22499 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#22344_alt#22491_size#22500 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22498 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_est#22501 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
# reuses kernel_06e6fe378c80427c9a3057135894013d

# block kernel 113
# arguments: ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_nnz_count#22495 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#22344_nnz_count#22495_local#29283 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D, ##D_reached_heavy#22344_nnz_count#22495
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_1bb6ec249f5b413bb81751395f97011f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v23)
        v15 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v1[v43,v42]
                    let v45 = v0[v43,v42]
                        if !isequal(v45,false)
                            if !isequal(v44,Inf)
                                for v46 = 1:v23
                                    v15[v46,v42] <<min>>= (ifelse(v45,0,Inf) + v44 + v2[v46,v43])
                                end
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v47 = 1:v18
            for v48 = 1:v23
                v17[] += !isequal(v15[v48,v47],Inf)
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v0,v7,v1,v15,v2,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 114
# arguments: ##D_reached_heavy#22344_stored#22502 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#22344_stored#22503 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#22344_size#22504 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#22344_size#22505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#22344_to_sparse#22506 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_to_sparse#22506, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
# reuses kernel_c538bee737db461196c026314d81dc4a

# block kernel 115
# arguments: #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
# reuses kernel_db8bbfbec1f74a59887d415720e389f6

# block kernel 116
# arguments: ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_552b2de97e144dd6a91beb6adc4a73f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v16 .= Inf
        for v41 = 1:v17
            for v42 = 1:v18
                let v43 = v1[v42,v41]
                    let v44 = v0[v42,v41]
                        if !isequal(v44,false)
                            if !isequal(v43,Inf)
                                for v45 = 1:v22
                                    let v46 = v2[v45,v42]
                                        if !isequal((ifelse(v44,0,Inf) + v43 + v46),Inf)
                                            v16[v45,v41] <<min>>= (ifelse(v44,0,Inf) + v43 + v46)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v16,v5,v6,v0,v7,v1,v8,v2,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 117
# arguments: ##D_reached_heavy#22344_use_dense#22496 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, ##D_reached_heavy#22344_use_dense#22496, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4edc2e5b27a644429a3f144894ba8f57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 118
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_e5e0b4ab441d4431b100c5b819932943(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v1[v42,v41]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 119
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_bb6fe601d1b64b3dbb53076b19c13765(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v1[v42,v41]
            end
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 120
# arguments: #bucket#22337 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#22318 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#22317 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#22319_prev#22367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#22341_alt#22459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_alt#22491 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22366_alt#22475 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_alt#22508 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#22319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#22344 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#22325 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#22322 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22366 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#22368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #remaining#22338 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#22347 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#22337_local#29659 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#22318_local#29662 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#22317_local#29665 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#22338_local#29668 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#22319_prev#22367, ##D_reached#22341_alt#22459, ##D_reached_heavy#22344_alt#22491, ##D_reached_heavy#22344_in_dense#22494, ##active#22366_alt#22475, ##active#22368_alt#22508, ##active#22368_in_dense#22511, #D_bucket#22319, #D_reached_heavy#22344, #G_H#22325, #G_L#22322, #active#22366, #active#22368, #bucket#22337, #condition#22347, #delta#22317, #start#22318, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{Inf, Float64}(Inf)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_6e6652dad99140c0ba720be8665f2d3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v19 .= 0
        v19[] := v0[]
        v20 .= Inf
        v20[] := v2[]
        v21 .= 0.0
        v21[] := v3[]
        v19[] += 1
        v22 .= 0
        for v47 = 1:v23
            for v48 = 1:v24
                let v49 = v1[v48,v47]
                    v22[] += Finch.and((v49 >= (v20[] + (v19[] * v21[]))),!isequal(v49,Inf))
                end
            end
        end
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= (v22[] > 0)
        v0 .= 0
        v0[] := v19[]
        return v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0,v18,v3,v2,v1
    end
end)

# block kernel 121
# arguments: ##D_reached_heavy#22344_in_dense#22494 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached_heavy#22344_in_alt#22507 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached_heavy#22344_in_alt#22507, ##active#22368_in_dense#22511, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_182a0762ae694b27a0077066c62a7d3f(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v3,v1,v2
    end
end)

# block kernel 122
# arguments: ##active#22368_in_dense#22511 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22368_in_alt#22524 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22368_in_alt#22524, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2fc0e3da9c3a4369b1c328be7f8da7ed(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 123
# arguments: #init_arg#22361 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22362 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22359 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#22359, #init_arg#22361, #init_arg#22362, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc6bd21fdfc6472386f5a0731589e60a(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 124
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#22361 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#22362 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#22369, #init_arg#22361, #init_arg#22362, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_0075c3daf1bb4c43bfa8cc58ff1ea5d0(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v4[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        return v4,v1,v2,v0,v3
    end
end)

# block kernel 125
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#22359 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_nnz_count#22529 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#22359_local#29744 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ##D_new_nnz_count#22529_local#29747 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#22369, #active#22370, #changed#22359, D, D_new, G, #D_new_nnz_count#22529
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3fc9bc47740c4c8bba10b6f60a34b1ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v4 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v4[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        v8 .= 0
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v4[v24,v23]
                    v8[] += !isequal(v25,Inf)
                    v0[v24,v23] <<min>>= v25
                end
            end
        end
        v7 .= false
        for v26 = 1:v9
            for v27 = 1:v10
                v7[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v5 .= false
        v5[] := v7[]
        v6 .= 0
        v6[] := v8[]
        return v2,v3,v5,v0,v4,v1,v6
    end
end)

# block kernel 126
# arguments: #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#22359 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_alt#22525, #D_new_in_dense#22528, #D_prev#22369, #active#22370, #changed#22359, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9b85cfd388934ff2a0f35b1415467508(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 127
# arguments: ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#22359 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_in_dense#22528, #D_prev#22369, #active#22370, #changed#22359, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6c0d9c10cbf0433097fa9afa8c312c9f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 128
# arguments: ###active#22370_alt#22542_size#22550 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22370_alt#22542_size#22551 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_size#22548 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_size#22549 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_est#22552 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_use_dense#22547 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_use_dense#22547, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_054ea3d428a54d24a450dcb2f2bad8e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min((v0[] * v1[]),(v2[] * v3[]))
        v12[] := (v11[] > (0.04 * (v2[] * v3[])))
        return v4,v12,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 129
# arguments: #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22370_nnz_count#22546 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#22370_nnz_count#22546_local#29894 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#22370_alt#22542, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G, ##active#22370_nnz_count#22546
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_46839231c82141119ab250856bb7a313(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= 0
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        v6[v24,v23] := !isequal(v26,v25)
                        v8[] += !isequal(!isequal(v26,v25),false)
                    end
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v2,v3,v0,v6,v1,v4,v5,v7
    end
end)

# block kernel 130
# arguments: ##active#22370_stored#22553 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22370_stored#22554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#22370_size#22555 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_size#22556 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_use_dense#22547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22370_to_sparse#22557 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_to_sparse#22557, ##active#22370_use_dense#22547, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dae6056f515849e5b402047615d3e1d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v4,v12,v11,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 131
# arguments: #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#22370_use_dense#22547 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#22370_alt#22542, ##active#22370_use_dense#22547, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_8603ced7b3624b48b3e1974c90eeb0dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= false
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,false)
                        v7[v23,v22] <<Finch.initwrite(false)>>= v24
                    end
                end
            end
        end
        return v7,v1,v2,v3,v0,v4,v5,v6
    end
end)

# block kernel 132
# arguments: #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_use_dense#22547 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#22370_alt#22542, ##active#22370_use_dense#22547, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_dbd98afc066344c1981cd17a8f6db553(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7 .= false
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v1[v23,v22]
                    let v25 = v0[v23,v22]
                        if !isequal(!isequal(v25,v24),false)
                            v7[v23,v22] <<Finch.initwrite(false)>>= !isequal(v25,v24)
                        end
                    end
                end
            end
        end
        return v7,v2,v3,v0,v4,v1,v5,v6
    end
end)

# block kernel 133
# arguments: ##active#22370_use_dense#22547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, ##active#22370_use_dense#22547, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d954c3707e1a4b07ac51c82b7164f256(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v0[]
        return v1,v8,v0,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 134
# arguments: #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_467c012136514897abda85a4ac5527e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                if v0[v23,v22]
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        return v3,v4,v5,v2,v0,v1,v6,v7
    end
end)

# block kernel 135
# arguments: ##D_new_alt#22525_size#22533 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_alt#22525_size#22534 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22531 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22532 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#22535 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((v0[] * v1[]),(v2[] * v3[]))
        v13[] := (v12[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v13,v7,v8,v9,v10,v11
    end
end)

# block kernel 136
# arguments: #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_nnz_count#22529 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#22529_local#30210 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G, #D_new_nnz_count#22529
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_15dd465e3a46496591652f8698c06e45(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v7 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    let v27 = v0[v25,v24]
                        if !isequal(v27,false)
                            if !isequal(v26,Inf)
                                for v28 = 1:v15
                                    v7[v28,v24] <<min>>= (ifelse(v27,0,Inf) + v26 + v2[v28,v25])
                                end
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v29 = 1:v10
            for v30 = 1:v15
                v9[] += !isequal(v7[v30,v29],Inf)
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v3,v4,v5,v6,v0,v1,v7,v2,v8
    end
end)

# block kernel 137
# arguments: #D_new_stored#22536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_stored#22537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#22538 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22539 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#22540 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_to_sparse#22540, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v4,v5,v6,v13,v12,v7,v8,v9,v10,v11
    end
end)

# block kernel 138
# arguments: D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_53c83be71512435ca115695deeea0689(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v0[v24,v23]
                    if !isequal(v25,Inf)
                        v8[v24,v23] <<Finch.initwrite(Inf)>>= v25
                    end
                end
            end
        end
        return v1,v2,v8,v3,v4,v5,v6,v0,v7
    end
end)

# block kernel 139
# arguments: #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_68d6111685334d929132e89b27f696f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        if !isequal(v26,false)
                            if !isequal(v25,Inf)
                                for v27 = 1:v14
                                    let v28 = v2[v27,v24]
                                        if !isequal((ifelse(v26,0,Inf) + v25 + v28),Inf)
                                            v8[v27,v23] <<min>>= (ifelse(v26,0,Inf) + v25 + v28)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v3,v4,v8,v5,v6,v0,v1,v7,v2
    end
end)

# block kernel 140
# arguments: ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_b6288e58f729419aa7ba8853da763d5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v22 = 1:v8
            for v23 = 1:v9
                if v0[v23,v22]
                    v2[v23,v22] := v1[v23,v22]
                end
            end
        end
        return v0,v3,v4,v2,v5,v1,v6,v7
    end
end)

# block kernel 141
# arguments: ##D_new_alt#22525_size#22533 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_alt#22525_size#22534 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22531 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22532 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#22535 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
# reuses kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee

# block kernel 142
# arguments: ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_nnz_count#22529 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#22529_local#30403 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_prev#22369, #active#22370, D, D_new, G, #D_new_nnz_count#22529
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2efb2b17b354408f92fc52e1689aa0fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v15)
        v7 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v1[v25,v24]
                    let v27 = v0[v25,v24]
                        if !isequal(v27,false)
                            if !isequal(v26,Inf)
                                for v28 = 1:v15
                                    v7[v28,v24] <<min>>= (ifelse(v27,0,Inf) + v26 + v2[v28,v25])
                                end
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v29 = 1:v10
            for v30 = 1:v15
                v9[] += !isequal(v7[v30,v29],Inf)
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v0,v3,v4,v5,v6,v1,v7,v2,v8
    end
end)

# block kernel 143
# arguments: #D_new_stored#22536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_stored#22537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#22538 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#22539 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#22540 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_to_sparse#22540, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
# reuses kernel_c1c1cbe9d2d84b9490131af8c8bf1dce

# block kernel 144
# arguments: D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
# reuses kernel_53c83be71512435ca115695deeea0689

# block kernel 145
# arguments: ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_e5f043efc4594678ae93d169edb94f61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v14)
        v8 .= Inf
        for v23 = 1:v9
            for v24 = 1:v10
                let v25 = v1[v24,v23]
                    let v26 = v0[v24,v23]
                        if !isequal(v26,false)
                            if !isequal(v25,Inf)
                                for v27 = 1:v14
                                    let v28 = v2[v27,v24]
                                        if !isequal((ifelse(v26,0,Inf) + v25 + v28),Inf)
                                            v8[v27,v23] <<min>>= (ifelse(v26,0,Inf) + v25 + v28)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v0,v3,v8,v4,v5,v6,v1,v7,v2
    end
end)

# block kernel 146
# arguments: #D_new_use_dense#22530 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_in_dense#22528, #D_new_use_dense#22530, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_eedec36e2cf54e228fcf9fb94a65b82e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v9,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 147
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_in_dense#22528, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_292e67a9206643d7bba38f3fb3576c74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v23 = 1:v9
            for v24 = 1:v10
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        return v2,v3,v4,v5,v6,v7,v0,v1,v8
    end
end)

# block kernel 148
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_in_dense#22528, #D_prev#22369, #active#22370, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_0ed127ff33e1462fbabfd4962d794f9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v23 = 1:v9
            for v24 = 1:v10
                v0[v24,v23] <<min>>= v1[v24,v23]
            end
        end
        return v2,v3,v1,v4,v5,v6,v0,v7,v8
    end
end)

# block kernel 149
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#22369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_alt#22542 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#22525 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#22370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#22359 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#22359_local#30621 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#22370_alt#22542, ##active#22370_in_dense#22545, #D_new_alt#22525, #D_new_in_dense#22528, #D_prev#22369, #active#22370, #changed#22359, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_39028659ea9f4aa98e4231f4a563d5c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= false
        for v25 = 1:v11
            for v26 = 1:v12
                v10[] |= !isequal(v0[v26,v25],v1[v26,v25])
            end
        end
        v9 .= false
        v9[] := v10[]
        return v2,v3,v4,v5,v1,v6,v9,v0,v7,v8
    end
end)

# block kernel 150
# arguments: #D_new_in_dense#22528 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_alt#22541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_in_dense#22545, #D_new_in_alt#22541, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1d17e6d3ef7442adbec5e08175f5458e(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 151
# arguments: ##active#22370_in_dense#22545 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#22370_in_alt#22558 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#22370_in_alt#22558, D
# reuses kernel_2fc0e3da9c3a4369b1c328be7f8da7ed

glam_alloc_1(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1(1, 1)))
glam_alloc_2() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2()))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_22349, _condition_22350, __ok_22349_local_22579, _delta_22317, _start_22318, __start_22318_local_22596, _init_arg_22320, _init_arg_22321, _D_bucket_22319, _ok_22328, _condition_22348, __delta_22317_local_22625, __ok_22328_local_22628, _D_reached_22333, __D_reached_22333_nnz_count_22395, _bucket_22329, _remaining_22330, _condition_22336, _init_arg_22371, _init_arg_22372, _active_22364, __active_22364_nnz_count_22412, _init_arg_22392, _init_arg_22393, __D_reached_22333_alt_22391, _init_arg_22409, _init_arg_22410, __active_22364_alt_22408, _lo_22331, _hi_22332, _changed_22351, _D_prev_22352, __D_reached_22333_in_dense_22394, __active_22364_in_dense_22411, __lo_22331_local_22787, __hi_22332_local_22790, __changed_22351_local_22793, ___D_reached_22333_nnz_count_22395_local_22796, __D_bucket_22319_prev_22363, __lo_22331_local_22893, __hi_22332_local_22896, __active_22364_size_22414, __active_22364_size_22415, ___active_22364_alt_22408_size_22416, ___active_22364_alt_22408_size_22417, __active_22364_est_22418, __active_22364_use_dense_22413, ___active_22364_nnz_count_22412_local_23039, __active_22364_stored_22419, __active_22364_stored_22420, __active_22364_size_22421, __active_22364_size_22422, __active_22364_to_sparse_22423, __D_reached_22333_size_22397, __D_reached_22333_size_22398, ___D_reached_22333_alt_22391_size_22399, ___D_reached_22333_alt_22391_size_22400, __D_reached_22333_est_22401, __D_reached_22333_use_dense_22396, ___D_reached_22333_nnz_count_22395_local_23513, __D_reached_22333_stored_22402, __D_reached_22333_stored_22403, __D_reached_22333_size_22404, __D_reached_22333_size_22405, __D_reached_22333_to_sparse_22406, ___D_reached_22333_nnz_count_22395_local_23788, __changed_22351_local_24094, __D_reached_22333_in_alt_22407, __active_22364_in_alt_22424, ___active_22364_nnz_count_22412_local_24157, __bucket_22329_local_22831, __start_22318_local_22834, __delta_22317_local_22837, __remaining_22330_local_22840, _G_L_22322, _G_H_22325, __delta_22317_local_22663, _D_reached_22341, __D_reached_22341_nnz_count_22429, _bucket_22337, _remaining_22338, _condition_22347, _lo_22339, _hi_22340, _changed_22355, _D_prev_22356, __lo_22339_local_24256, __hi_22340_local_24259, _init_arg_22379, _init_arg_22380, __D_bucket_22319_prev_22365, _active_22366, __active_22366_nnz_count_22446, __changed_22355_local_24357, ___D_reached_22341_nnz_count_22429_local_24360, _init_arg_22426, _init_arg_22427, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, _init_arg_22443, _init_arg_22444, __active_22366_alt_22442, __active_22366_in_dense_22445, __lo_22339_local_24515, __hi_22340_local_24518, __active_22366_size_22448, __active_22366_size_22449, ___active_22366_alt_22442_size_22450, ___active_22366_alt_22442_size_22451, __active_22366_est_22452, __active_22366_use_dense_22447, ___active_22366_nnz_count_22446_local_24673, __active_22366_stored_22453, __active_22366_stored_22454, __active_22366_size_22455, __active_22366_size_22456, __active_22366_to_sparse_22457, __D_reached_22341_size_22431, __D_reached_22341_size_22432, ___D_reached_22341_alt_22425_size_22433, ___D_reached_22341_alt_22425_size_22434, __D_reached_22341_est_22435, __D_reached_22341_use_dense_22430, ___D_reached_22341_nnz_count_22429_local_25187, __D_reached_22341_stored_22436, __D_reached_22341_stored_22437, __D_reached_22341_size_22438, __D_reached_22341_size_22439, __D_reached_22341_to_sparse_22440, ___D_reached_22341_nnz_count_22429_local_25490, __changed_22355_local_25840, __D_reached_22341_in_alt_22441, ___D_reached_22341_nnz_count_22429_local_25879, __active_22366_in_alt_22458, _init_arg_22383, _init_arg_22384, __D_bucket_22319_prev_22367, _active_22368, __active_22368_nnz_count_22512, _D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, __bucket_22337_local_26005, __start_22318_local_26008, __delta_22317_local_26011, __remaining_22338_local_26014, ___D_reached_heavy_22344_nnz_count_22495_local_26017, _init_arg_22492, _init_arg_22493, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, _init_arg_22509, _init_arg_22510, __active_22368_alt_22508, __active_22368_in_dense_22511, _init_arg_22460, _init_arg_22461, __D_reached_22341_alt_22459, _init_arg_22476, _init_arg_22477, __active_22366_alt_22475, __D_reached_22341_in_dense_22462, __active_22366_in_dense_22478, __lo_22339_local_26289, __hi_22340_local_26292, __changed_22355_local_26295, ___D_reached_22341_nnz_count_22429_local_26298, __lo_22339_local_26375, __hi_22340_local_26378, __active_22366_size_22480, __active_22366_size_22481, ___active_22366_alt_22475_size_22482, ___active_22366_alt_22475_size_22483, __active_22366_est_22484, __active_22366_use_dense_22479, ___active_22366_nnz_count_22446_local_26597, __active_22366_stored_22485, __active_22366_stored_22486, __active_22366_size_22487, __active_22366_size_22488, __active_22366_to_sparse_22489, __D_reached_22341_size_22464, __D_reached_22341_size_22465, ___D_reached_22341_alt_22459_size_22466, ___D_reached_22341_alt_22459_size_22467, __D_reached_22341_est_22468, __D_reached_22341_use_dense_22463, ___D_reached_22341_nnz_count_22429_local_27291, __D_reached_22341_stored_22469, __D_reached_22341_stored_22470, __D_reached_22341_size_22471, __D_reached_22341_size_22472, __D_reached_22341_to_sparse_22473, ___D_reached_22341_nnz_count_22429_local_27694, __changed_22355_local_28164, __D_reached_22341_in_alt_22474, __active_22366_in_alt_22490, ___active_22366_nnz_count_22446_local_28283, __active_22368_size_22514, __active_22368_size_22515, ___active_22368_alt_22508_size_22516, ___active_22368_alt_22508_size_22517, __active_22368_est_22518, __active_22368_use_dense_22513, ___active_22368_nnz_count_22512_local_28410, __active_22368_stored_22519, __active_22368_stored_22520, __active_22368_size_22521, __active_22368_size_22522, __active_22368_to_sparse_22523, __D_reached_heavy_22344_size_22497, __D_reached_heavy_22344_size_22498, ___D_reached_heavy_22344_alt_22491_size_22499, ___D_reached_heavy_22344_alt_22491_size_22500, __D_reached_heavy_22344_est_22501, __D_reached_heavy_22344_use_dense_22496, ___D_reached_heavy_22344_nnz_count_22495_local_28960, __D_reached_heavy_22344_stored_22502, __D_reached_heavy_22344_stored_22503, __D_reached_heavy_22344_size_22504, __D_reached_heavy_22344_size_22505, __D_reached_heavy_22344_to_sparse_22506, ___D_reached_heavy_22344_nnz_count_22495_local_29283, __bucket_22337_local_29659, __start_22318_local_29662, __delta_22317_local_29665, __remaining_22338_local_29668, __D_reached_heavy_22344_in_alt_22507, __active_22368_in_alt_22524, _init_arg_22361, _init_arg_22362, _changed_22359, _D_prev_22369, _active_22370, __active_22370_nnz_count_22546, D_new, _D_new_nnz_count_22529, __changed_22359_local_29744, __D_new_nnz_count_22529_local_29747, _init_arg_22526, _init_arg_22527, _D_new_alt_22525, _D_new_in_dense_22528, _init_arg_22543, _init_arg_22544, __active_22370_alt_22542, __active_22370_in_dense_22545, __active_22370_size_22548, __active_22370_size_22549, ___active_22370_alt_22542_size_22550, ___active_22370_alt_22542_size_22551, __active_22370_est_22552, __active_22370_use_dense_22547, ___active_22370_nnz_count_22546_local_29894, __active_22370_stored_22553, __active_22370_stored_22554, __active_22370_size_22555, __active_22370_size_22556, __active_22370_to_sparse_22557, _D_new_size_22531, _D_new_size_22532, __D_new_alt_22525_size_22533, __D_new_alt_22525_size_22534, _D_new_est_22535, _D_new_use_dense_22530, __D_new_nnz_count_22529_local_30210, _D_new_stored_22536, _D_new_stored_22537, _D_new_size_22538, _D_new_size_22539, _D_new_to_sparse_22540, __D_new_nnz_count_22529_local_30403, __changed_22359_local_30621, _D_new_in_alt_22541, __active_22370_in_alt_22558
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_22349 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_22350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_22349_local_22579 = Finch.Scalar{true, Bool}(true)
    (_condition_22350, D, G, ) = kernel_c531b8d993ae4fd9a1845839a11c3cd7(S, G, D, _ok_22349, _condition_22350, __ok_22349_local_22579, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_22349_local_22579 = glam_release!(__ok_22349_local_22579, glam_args)
    _ok_22349 = glam_release!(_ok_22349, glam_args)
    if _condition_22350[]
        _condition_22350 = glam_release!(_condition_22350, glam_args)
        _delta_22317 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_22318 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_22318_local_22596 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_22317, _start_22318, D, G, ) = kernel_73592586c6b94fbfb689a719bc0175f6(D, G, _delta_22317, _start_22318, __start_22318_local_22596, finch_size(D, 0), finch_size(D, 1))
        __start_22318_local_22596 = glam_release!(__start_22318_local_22596, glam_args)
        _init_arg_22320 = glam_size(D, 0)
        _init_arg_22321 = glam_size(D, 1)
        _D_bucket_22319 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22320[]) * Int(_init_arg_22321[]))), Int(_init_arg_22321[])), Int(_init_arg_22320[])))
        _ok_22328 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_22348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_22317_local_22625 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_22328_local_22628 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_22319, _condition_22348, _delta_22317, _init_arg_22320, _init_arg_22321, _start_22318, D, G, ) = kernel_2c1bdc5a6ce64f609d70db794378252b(G, _delta_22317, _D_bucket_22319, _init_arg_22320, _init_arg_22321, _start_22318, D, _ok_22328, _condition_22348, __delta_22317_local_22625, __ok_22328_local_22628, finch_size(G, 0), finch_size(G, 1))
        __delta_22317_local_22625 = glam_release!(__delta_22317_local_22625, glam_args)
        __ok_22328_local_22628 = glam_release!(__ok_22328_local_22628, glam_args)
        _ok_22328 = glam_release!(_ok_22328, glam_args)
        if _condition_22348[]
            _condition_22348 = glam_release!(_condition_22348, glam_args)
            _D_reached_22333 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22320[]) * Int(_init_arg_22321[]))), Int(_init_arg_22321[])), Int(_init_arg_22320[])))
            _init_arg_22320 = glam_release!(_init_arg_22320, glam_args)
            _init_arg_22321 = glam_release!(_init_arg_22321, glam_args)
            __D_reached_22333_nnz_count_22395 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __D_reached_22333_nnz_count_22395 = glam_release!(__D_reached_22333_nnz_count_22395, glam_args)
            _bucket_22329 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_22330 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_22336 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_22319, _D_reached_22333, _bucket_22329, _condition_22336, _delta_22317, _start_22318, D, G, ) = kernel_44ec79d53ed845e6a1059804fec40de3(_D_bucket_22319, _D_reached_22333, _delta_22317, _start_22318, D, G, _bucket_22329, _remaining_22330, _condition_22336)
            _remaining_22330 = glam_release!(_remaining_22330, glam_args)
            _init_arg_22371 = glam_size(_D_bucket_22319, 0)
            _init_arg_22372 = glam_size(_D_bucket_22319, 1)
            _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
            _active_22364 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22371[]) * Int(_init_arg_22372[]))), Int(_init_arg_22372[])), Int(_init_arg_22371[])))
            _init_arg_22371 = glam_release!(_init_arg_22371, glam_args)
            _init_arg_22372 = glam_release!(_init_arg_22372, glam_args)
            __active_22364_nnz_count_22412 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_22364_nnz_count_22412 = glam_release!(__active_22364_nnz_count_22412, glam_args)
            _init_arg_22392 = glam_size(_D_reached_22333, 0)
            _init_arg_22393 = glam_size(_D_reached_22333, 1)
            _D_reached_22333 = glam_release!(_D_reached_22333, glam_args)
            __D_reached_22333_alt_22391 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22392[]) * Int(_init_arg_22393[]))), Int(_init_arg_22393[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22392[]) + 1)), zeros(Bool, Int(_init_arg_22392[]) * Int(_init_arg_22393[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22392[])))
            _init_arg_22392 = glam_release!(_init_arg_22392, glam_args)
            _init_arg_22393 = glam_release!(_init_arg_22393, glam_args)
            _init_arg_22409 = glam_size(_active_22364, 0)
            _init_arg_22410 = glam_size(_active_22364, 1)
            __active_22364_alt_22408 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22409[]) * Int(_init_arg_22410[]))), Int(_init_arg_22410[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22409[]) + 1)), zeros(Bool, Int(_init_arg_22409[]) * Int(_init_arg_22410[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22409[])))
            _init_arg_22409 = glam_release!(_init_arg_22409, glam_args)
            _init_arg_22410 = glam_release!(_init_arg_22410, glam_args)
            while _condition_22336[]
                _condition_22336 = glam_release!(_condition_22336, glam_args)
                _lo_22331 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22332 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_22351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, _bucket_22329, _changed_22351, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_13816b722a454145b98f6c551ffb0855(_start_22318, _bucket_22329, _delta_22317, __D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, D, G, _lo_22331, _hi_22332, _changed_22351)
                while _changed_22351[]
                    _changed_22351 = glam_release!(_changed_22351, glam_args)
                    _D_prev_22352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_22333 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_22351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_reached_22333_in_dense_22394 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_22364_in_dense_22411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_reached_22333_nnz_count_22395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __lo_22331_local_22787 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_22332_local_22790 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_22351_local_22793 = Finch.Scalar{false, Bool}(false)
                    ___D_reached_22333_nnz_count_22395_local_22796 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_reached_22333, _active_22364, _bucket_22329, _changed_22351, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_nnz_count_22395, ) = kernel_5969b189f50b435c8ce8a99f2bcc2111(D, _lo_22331, _hi_22332, G, __D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, _bucket_22329, _delta_22317, _start_22318, _D_prev_22352, _D_bucket_22319, _D_reached_22333, _changed_22351, __D_reached_22333_in_dense_22394, __active_22364_in_dense_22411, __D_reached_22333_nnz_count_22395, __lo_22331_local_22787, __hi_22332_local_22790, __changed_22351_local_22793, ___D_reached_22333_nnz_count_22395_local_22796, finch_size(D, 0), finch_size(D, 1))
                    ___D_reached_22333_nnz_count_22395_local_22796 = glam_release!(___D_reached_22333_nnz_count_22395_local_22796, glam_args)
                    __D_reached_22333_nnz_count_22395 = glam_release!(__D_reached_22333_nnz_count_22395, glam_args)
                    __changed_22351_local_22793 = glam_release!(__changed_22351_local_22793, glam_args)
                    __hi_22332_local_22790 = glam_release!(__hi_22332_local_22790, glam_args)
                    __lo_22331_local_22787 = glam_release!(__lo_22331_local_22787, glam_args)
                    _D_prev_22352 = glam_release!(_D_prev_22352, glam_args)
                    while _changed_22351[]
                        _changed_22351 = glam_release!(_changed_22351, glam_args)
                        _D_prev_22352 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_22331_local_22893 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_22332_local_22896 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_4e717332575f47a9b9eaade32cf31745(D, _lo_22331, _hi_22332, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _start_22318, G, _D_prev_22352, _D_bucket_22319, __lo_22331_local_22893, __hi_22332_local_22896, finch_size(D, 0), finch_size(D, 1))
                        __D_reached_22333_in_dense_22394 = glam_release!(__D_reached_22333_in_dense_22394, glam_args)
                        __active_22364_in_dense_22411 = glam_release!(__active_22364_in_dense_22411, glam_args)
                        __hi_22332_local_22896 = glam_release!(__hi_22332_local_22896, glam_args)
                        __lo_22331_local_22893 = glam_release!(__lo_22331_local_22893, glam_args)
                        __active_22364_size_22414 = glam_size(_active_22364, 0)
                        __active_22364_size_22415 = glam_size(_active_22364, 1)
                        ___active_22364_alt_22408_size_22416 = glam_size(__active_22364_alt_22408, 0)
                        ___active_22364_alt_22408_size_22417 = glam_size(__active_22364_alt_22408, 1)
                        __active_22364_est_22418 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_22364_use_dense_22413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_e81aec40ad3d43b1b08d9d9305fa8234(___active_22364_alt_22408_size_22416, ___active_22364_alt_22408_size_22417, __active_22364_size_22414, __active_22364_size_22415, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_est_22418, __active_22364_use_dense_22413)
                        ___active_22364_alt_22408_size_22416 = glam_release!(___active_22364_alt_22408_size_22416, glam_args)
                        ___active_22364_alt_22408_size_22417 = glam_release!(___active_22364_alt_22408_size_22417, glam_args)
                        __active_22364_est_22418 = glam_release!(__active_22364_est_22418, glam_args)
                        __active_22364_size_22414 = glam_release!(__active_22364_size_22414, glam_args)
                        __active_22364_size_22415 = glam_release!(__active_22364_size_22415, glam_args)
                        if __active_22364_use_dense_22413[]
                            _active_22364 = glam_release!(_active_22364, glam_args)
                            _active_22364 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22319_prev_22363, 0), finch_size(__D_bucket_22319_prev_22363, 1), ))
                            __active_22364_nnz_count_22412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_22364_nnz_count_22412_local_23039 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_nnz_count_22412, ) = kernel_71848c12a85f4c97b91fe3a309c1cda3(__D_bucket_22319_prev_22363, _D_bucket_22319, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_prev_22352, _D_reached_22333, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, _active_22364, __active_22364_nnz_count_22412, ___active_22364_nnz_count_22412_local_23039, finch_size(__D_bucket_22319_prev_22363, 0), finch_size(__D_bucket_22319_prev_22363, 1))
                            ___active_22364_nnz_count_22412_local_23039 = glam_release!(___active_22364_nnz_count_22412_local_23039, glam_args)
                            __active_22364_use_dense_22413 = glam_release!(__active_22364_use_dense_22413, glam_args)
                            __active_22364_stored_22419 = glam_nnz(_active_22364, __active_22364_nnz_count_22412, 0)
                            __active_22364_stored_22420 = glam_nnz(_active_22364, __active_22364_nnz_count_22412, 1)
                            __active_22364_nnz_count_22412 = glam_release!(__active_22364_nnz_count_22412, glam_args)
                            __active_22364_size_22421 = glam_size(_active_22364, 0)
                            __active_22364_size_22422 = glam_size(_active_22364, 1)
                            __active_22364_use_dense_22413 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_22364_to_sparse_22423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_to_sparse_22423, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_618e1c3a5e8248dfa86efa6d16a08eee(__active_22364_stored_22419, __active_22364_stored_22420, __active_22364_size_22421, __active_22364_size_22422, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_use_dense_22413, __active_22364_to_sparse_22423)
                            __active_22364_size_22421 = glam_release!(__active_22364_size_22421, glam_args)
                            __active_22364_size_22422 = glam_release!(__active_22364_size_22422, glam_args)
                            __active_22364_stored_22419 = glam_release!(__active_22364_stored_22419, glam_args)
                            __active_22364_stored_22420 = glam_release!(__active_22364_stored_22420, glam_args)
                            if __active_22364_to_sparse_22423[]
                                __active_22364_to_sparse_22423 = glam_release!(__active_22364_to_sparse_22423, glam_args)
                                __active_22364_alt_22408 = glam_release!(__active_22364_alt_22408, glam_args)
                                __active_22364_alt_22408 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_22364, 0), finch_size(_active_22364, 1), ))
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_f15b592da4fc45f8acafb4233a033a2e(_active_22364, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_alt_22408, finch_size(_active_22364, 0), finch_size(_active_22364, 1))
                            else
                                __active_22364_to_sparse_22423 = glam_release!(__active_22364_to_sparse_22423, glam_args)
                            end
                        else
                            __active_22364_alt_22408 = glam_release!(__active_22364_alt_22408, glam_args)
                            __active_22364_alt_22408 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_22319_prev_22363, 0), finch_size(__D_bucket_22319_prev_22363, 1), ))
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_8a24adb2ce5a4dab96e2b88158b64d4d(__D_bucket_22319_prev_22363, _D_bucket_22319, __D_reached_22333_alt_22391, __active_22364_use_dense_22413, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_alt_22408, finch_size(__D_bucket_22319_prev_22363, 0), finch_size(__D_bucket_22319_prev_22363, 1))
                        end
                        __active_22364_in_dense_22411 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, __active_22364_use_dense_22413, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_07d24115c4bf4899951850b35a5208a0(__active_22364_use_dense_22413, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __active_22364_in_dense_22411)
                        if __active_22364_use_dense_22413[]
                            __active_22364_use_dense_22413 = glam_release!(__active_22364_use_dense_22413, glam_args)
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_63cb64a0de5148f98efc16aa2fdfbbce(_active_22364, _D_bucket_22319, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, finch_size(_active_22364, 0), finch_size(_active_22364, 1))
                            __D_reached_22333_size_22397 = glam_size(_D_reached_22333, 0)
                            __D_reached_22333_size_22398 = glam_size(_D_reached_22333, 1)
                            ___D_reached_22333_alt_22391_size_22399 = glam_size(__D_reached_22333_alt_22391, 0)
                            ___D_reached_22333_alt_22391_size_22400 = glam_size(__D_reached_22333_alt_22391, 1)
                            __D_reached_22333_est_22401 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __D_reached_22333_use_dense_22396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_816f5b06ad3544df92891a2512ceaabb(___D_reached_22333_alt_22391_size_22399, ___D_reached_22333_alt_22391_size_22400, __D_reached_22333_size_22397, __D_reached_22333_size_22398, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_est_22401, __D_reached_22333_use_dense_22396)
                            ___D_reached_22333_alt_22391_size_22399 = glam_release!(___D_reached_22333_alt_22391_size_22399, glam_args)
                            ___D_reached_22333_alt_22391_size_22400 = glam_release!(___D_reached_22333_alt_22391_size_22400, glam_args)
                            __D_reached_22333_est_22401 = glam_release!(__D_reached_22333_est_22401, glam_args)
                            __D_reached_22333_size_22397 = glam_release!(__D_reached_22333_size_22397, glam_args)
                            __D_reached_22333_size_22398 = glam_release!(__D_reached_22333_size_22398, glam_args)
                            if __D_reached_22333_use_dense_22396[]
                                _D_reached_22333 = glam_release!(_D_reached_22333, glam_args)
                                _D_reached_22333 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22364, 0), finch_size(G, 1), ))
                                __D_reached_22333_nnz_count_22395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___D_reached_22333_nnz_count_22395_local_23513 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_nnz_count_22395, ) = kernel_dc2cef1b801141da9e9e9880c0032058(_active_22364, _D_bucket_22319, G, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, _D_reached_22333, __D_reached_22333_nnz_count_22395, ___D_reached_22333_nnz_count_22395_local_23513, finch_size(_active_22364, 0), finch_size(_active_22364, 1), finch_size(G, 1))
                                ___D_reached_22333_nnz_count_22395_local_23513 = glam_release!(___D_reached_22333_nnz_count_22395_local_23513, glam_args)
                                __D_reached_22333_use_dense_22396 = glam_release!(__D_reached_22333_use_dense_22396, glam_args)
                                _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                                __D_reached_22333_stored_22402 = glam_nnz(_D_reached_22333, __D_reached_22333_nnz_count_22395, 0)
                                __D_reached_22333_stored_22403 = glam_nnz(_D_reached_22333, __D_reached_22333_nnz_count_22395, 1)
                                __D_reached_22333_nnz_count_22395 = glam_release!(__D_reached_22333_nnz_count_22395, glam_args)
                                __D_reached_22333_size_22404 = glam_size(_D_reached_22333, 0)
                                __D_reached_22333_size_22405 = glam_size(_D_reached_22333, 1)
                                __D_reached_22333_use_dense_22396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __D_reached_22333_to_sparse_22406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_to_sparse_22406, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_753bda571912478394fc8b65e5b05dc2(__D_reached_22333_stored_22402, __D_reached_22333_stored_22403, __D_reached_22333_size_22404, __D_reached_22333_size_22405, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_use_dense_22396, __D_reached_22333_to_sparse_22406)
                                __D_reached_22333_size_22404 = glam_release!(__D_reached_22333_size_22404, glam_args)
                                __D_reached_22333_size_22405 = glam_release!(__D_reached_22333_size_22405, glam_args)
                                __D_reached_22333_stored_22402 = glam_release!(__D_reached_22333_stored_22402, glam_args)
                                __D_reached_22333_stored_22403 = glam_release!(__D_reached_22333_stored_22403, glam_args)
                                if __D_reached_22333_to_sparse_22406[]
                                    __D_reached_22333_to_sparse_22406 = glam_release!(__D_reached_22333_to_sparse_22406, glam_args)
                                    __D_reached_22333_alt_22391 = glam_release!(__D_reached_22333_alt_22391, glam_args)
                                    __D_reached_22333_alt_22391 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22333, 0), finch_size(_D_reached_22333, 1), ))
                                    (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_4d185fd149124a7383dc91e39b8db0ec(_D_reached_22333, __D_bucket_22319_prev_22363, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_alt_22391, finch_size(_D_reached_22333, 0), finch_size(_D_reached_22333, 1))
                                else
                                    __D_reached_22333_to_sparse_22406 = glam_release!(__D_reached_22333_to_sparse_22406, glam_args)
                                end
                            else
                                __D_reached_22333_alt_22391 = glam_release!(__D_reached_22333_alt_22391, glam_args)
                                __D_reached_22333_alt_22391 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_22364, 0), finch_size(G, 1), ))
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_86c6f78e246548faa4a60db7c146babb(_active_22364, _D_bucket_22319, G, __D_bucket_22319_prev_22363, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, __D_reached_22333_alt_22391, finch_size(_active_22364, 0), finch_size(_active_22364, 1), finch_size(G, 1))
                                _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                            end
                        else
                            __active_22364_use_dense_22413 = glam_release!(__active_22364_use_dense_22413, glam_args)
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_44506b6515ee4f84a9943c6f196abae2(__active_22364_alt_22408, _D_bucket_22319, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, finch_size(__active_22364_alt_22408, 0), finch_size(__active_22364_alt_22408, 1))
                            __D_reached_22333_size_22397 = glam_size(_D_reached_22333, 0)
                            __D_reached_22333_size_22398 = glam_size(_D_reached_22333, 1)
                            ___D_reached_22333_alt_22391_size_22399 = glam_size(__D_reached_22333_alt_22391, 0)
                            ___D_reached_22333_alt_22391_size_22400 = glam_size(__D_reached_22333_alt_22391, 1)
                            __D_reached_22333_est_22401 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __D_reached_22333_use_dense_22396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_816f5b06ad3544df92891a2512ceaabb(___D_reached_22333_alt_22391_size_22399, ___D_reached_22333_alt_22391_size_22400, __D_reached_22333_size_22397, __D_reached_22333_size_22398, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_bucket_22319, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_est_22401, __D_reached_22333_use_dense_22396)
                            ___D_reached_22333_alt_22391_size_22399 = glam_release!(___D_reached_22333_alt_22391_size_22399, glam_args)
                            ___D_reached_22333_alt_22391_size_22400 = glam_release!(___D_reached_22333_alt_22391_size_22400, glam_args)
                            __D_reached_22333_est_22401 = glam_release!(__D_reached_22333_est_22401, glam_args)
                            __D_reached_22333_size_22397 = glam_release!(__D_reached_22333_size_22397, glam_args)
                            __D_reached_22333_size_22398 = glam_release!(__D_reached_22333_size_22398, glam_args)
                            if __D_reached_22333_use_dense_22396[]
                                _D_reached_22333 = glam_release!(_D_reached_22333, glam_args)
                                _D_reached_22333 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22364_alt_22408, 0), finch_size(G, 1), ))
                                __D_reached_22333_nnz_count_22395 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___D_reached_22333_nnz_count_22395_local_23788 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_nnz_count_22395, ) = kernel_6105693280c3434ba56660c614c39155(__active_22364_alt_22408, _D_bucket_22319, G, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_in_dense_22411, _D_prev_22352, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, _D_reached_22333, __D_reached_22333_nnz_count_22395, ___D_reached_22333_nnz_count_22395_local_23788, finch_size(__active_22364_alt_22408, 0), finch_size(__active_22364_alt_22408, 1), finch_size(G, 1))
                                ___D_reached_22333_nnz_count_22395_local_23788 = glam_release!(___D_reached_22333_nnz_count_22395_local_23788, glam_args)
                                __D_reached_22333_use_dense_22396 = glam_release!(__D_reached_22333_use_dense_22396, glam_args)
                                _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                                __D_reached_22333_stored_22402 = glam_nnz(_D_reached_22333, __D_reached_22333_nnz_count_22395, 0)
                                __D_reached_22333_stored_22403 = glam_nnz(_D_reached_22333, __D_reached_22333_nnz_count_22395, 1)
                                __D_reached_22333_nnz_count_22395 = glam_release!(__D_reached_22333_nnz_count_22395, glam_args)
                                __D_reached_22333_size_22404 = glam_size(_D_reached_22333, 0)
                                __D_reached_22333_size_22405 = glam_size(_D_reached_22333, 1)
                                __D_reached_22333_use_dense_22396 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __D_reached_22333_to_sparse_22406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_to_sparse_22406, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_753bda571912478394fc8b65e5b05dc2(__D_reached_22333_stored_22402, __D_reached_22333_stored_22403, __D_reached_22333_size_22404, __D_reached_22333_size_22405, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_use_dense_22396, __D_reached_22333_to_sparse_22406)
                                __D_reached_22333_size_22404 = glam_release!(__D_reached_22333_size_22404, glam_args)
                                __D_reached_22333_size_22405 = glam_release!(__D_reached_22333_size_22405, glam_args)
                                __D_reached_22333_stored_22402 = glam_release!(__D_reached_22333_stored_22402, glam_args)
                                __D_reached_22333_stored_22403 = glam_release!(__D_reached_22333_stored_22403, glam_args)
                                if __D_reached_22333_to_sparse_22406[]
                                    __D_reached_22333_to_sparse_22406 = glam_release!(__D_reached_22333_to_sparse_22406, glam_args)
                                    __D_reached_22333_alt_22391 = glam_release!(__D_reached_22333_alt_22391, glam_args)
                                    __D_reached_22333_alt_22391 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22333, 0), finch_size(_D_reached_22333, 1), ))
                                    (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_4d185fd149124a7383dc91e39b8db0ec(_D_reached_22333, __D_bucket_22319_prev_22363, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_alt_22391, finch_size(_D_reached_22333, 0), finch_size(_D_reached_22333, 1))
                                else
                                    __D_reached_22333_to_sparse_22406 = glam_release!(__D_reached_22333_to_sparse_22406, glam_args)
                                end
                            else
                                __D_reached_22333_alt_22391 = glam_release!(__D_reached_22333_alt_22391, glam_args)
                                __D_reached_22333_alt_22391 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__active_22364_alt_22408, 0), finch_size(G, 1), ))
                                (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_16ad849ebcff4cb0bf928fa21b85b241(__active_22364_alt_22408, _D_bucket_22319, G, __D_bucket_22319_prev_22363, __D_reached_22333_use_dense_22396, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, __D_reached_22333_alt_22391, finch_size(__active_22364_alt_22408, 0), finch_size(__active_22364_alt_22408, 1), finch_size(G, 1))
                                _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                            end
                        end
                        __D_reached_22333_in_dense_22394 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __D_reached_22333_use_dense_22396, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_f00632c8554e44249d8fdd3beeb9db90(__D_reached_22333_use_dense_22396, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, __D_reached_22333_in_dense_22394)
                        if __D_reached_22333_use_dense_22396[]
                            __D_reached_22333_use_dense_22396 = glam_release!(__D_reached_22333_use_dense_22396, glam_args)
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_cb9b4bfca7e24e839b782b7b4dcd3e25(D, _D_reached_22333, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, G, finch_size(D, 0), finch_size(D, 1))
                        else
                            __D_reached_22333_use_dense_22396 = glam_release!(__D_reached_22333_use_dense_22396, glam_args)
                            (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_0b7116b197094c71ab078e4d4b85b0e7(D, __D_reached_22333_alt_22391, __D_bucket_22319_prev_22363, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_prev_22352, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, G, finch_size(D, 0), finch_size(D, 1))
                        end
                        _changed_22351 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_22351_local_24094 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_reached_22333, _active_22364, _bucket_22329, _changed_22351, _delta_22317, _hi_22332, _lo_22331, _start_22318, D, G, ) = kernel_bf7eb1162cc94f998eb90fa4af7f1b61(D, _D_prev_22352, __D_bucket_22319_prev_22363, __D_reached_22333_alt_22391, __D_reached_22333_in_dense_22394, __active_22364_alt_22408, __active_22364_in_dense_22411, _D_reached_22333, _active_22364, _bucket_22329, _delta_22317, _hi_22332, _lo_22331, _start_22318, G, _changed_22351, __changed_22351_local_24094, finch_size(D, 0), finch_size(D, 1))
                        __changed_22351_local_24094 = glam_release!(__changed_22351_local_24094, glam_args)
                        _D_prev_22352 = glam_release!(_D_prev_22352, glam_args)
                    end
                    _changed_22351 = glam_release!(_changed_22351, glam_args)
                    __D_reached_22333_in_alt_22407 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_reached_22333_alt_22391, __D_reached_22333_in_alt_22407, __active_22364_alt_22408, __active_22364_in_dense_22411, _active_22364, _bucket_22329, _delta_22317, _start_22318, D, G, ) = kernel_cce65760398249218536cd31ae37c6c6(__D_reached_22333_in_dense_22394, __D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_dense_22411, _active_22364, _bucket_22329, _delta_22317, _start_22318, D, G, __D_reached_22333_in_alt_22407)
                    __D_bucket_22319_prev_22363 = glam_release!(__D_bucket_22319_prev_22363, glam_args)
                    __D_reached_22333_in_dense_22394 = glam_release!(__D_reached_22333_in_dense_22394, glam_args)
                    _D_reached_22333 = glam_release!(_D_reached_22333, glam_args)
                    _hi_22332 = glam_release!(_hi_22332, glam_args)
                    _lo_22331 = glam_release!(_lo_22331, glam_args)
                    if __D_reached_22333_in_alt_22407[]
                        __D_reached_22333_in_alt_22407 = glam_release!(__D_reached_22333_in_alt_22407, glam_args)
                    else
                        __D_reached_22333_in_alt_22407 = glam_release!(__D_reached_22333_in_alt_22407, glam_args)
                    end
                    __active_22364_in_alt_22424 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_reached_22333_alt_22391, __active_22364_alt_22408, __active_22364_in_alt_22424, _active_22364, _bucket_22329, _delta_22317, _start_22318, D, G, ) = kernel_31eed2d80cab4f38a8b9917dcfec5984(__active_22364_in_dense_22411, __D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, _bucket_22329, _delta_22317, _start_22318, D, G, __active_22364_in_alt_22424)
                    __active_22364_in_dense_22411 = glam_release!(__active_22364_in_dense_22411, glam_args)
                    if __active_22364_in_alt_22424[]
                        __active_22364_in_alt_22424 = glam_release!(__active_22364_in_alt_22424, glam_args)
                        _active_22364 = glam_release!(_active_22364, glam_args)
                        _active_22364 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22364_alt_22408, 0), finch_size(__active_22364_alt_22408, 1), ))
                        __active_22364_nnz_count_22412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_22364_nnz_count_22412_local_24157 = Finch.Scalar{0, Int64}(0)
                        (__D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, _bucket_22329, _delta_22317, _start_22318, D, G, __active_22364_nnz_count_22412, ) = kernel_cd5ca4d3864341c9bda56ac57b8cfde9(__active_22364_alt_22408, __D_reached_22333_alt_22391, _bucket_22329, _delta_22317, _start_22318, D, G, _active_22364, __active_22364_nnz_count_22412, ___active_22364_nnz_count_22412_local_24157, finch_size(__active_22364_alt_22408, 0), finch_size(__active_22364_alt_22408, 1))
                        ___active_22364_nnz_count_22412_local_24157 = glam_release!(___active_22364_nnz_count_22412_local_24157, glam_args)
                        __active_22364_nnz_count_22412 = glam_release!(__active_22364_nnz_count_22412, glam_args)
                    else
                        __active_22364_in_alt_22424 = glam_release!(__active_22364_in_alt_22424, glam_args)
                    end
                    break
                end
                _changed_22351 = glam_release!(_changed_22351, glam_args)
                _remaining_22330 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22336 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_22329_local_22831 = Finch.Scalar{0, Int64}(0)
                __start_22318_local_22834 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_22317_local_22837 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_22330_local_22840 = Finch.Scalar{0, Int64}(0)
                (__D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, _bucket_22329, _condition_22336, _delta_22317, _start_22318, D, G, ) = kernel_cc5998e72d4241c3ada40ab1a668cad2(_bucket_22329, D, _start_22318, _delta_22317, __D_reached_22333_alt_22391, __active_22364_alt_22408, _active_22364, G, _remaining_22330, _condition_22336, __bucket_22329_local_22831, __start_22318_local_22834, __delta_22317_local_22837, __remaining_22330_local_22840, finch_size(D, 0), finch_size(D, 1))
                __bucket_22329_local_22831 = glam_release!(__bucket_22329_local_22831, glam_args)
                __delta_22317_local_22837 = glam_release!(__delta_22317_local_22837, glam_args)
                __remaining_22330_local_22840 = glam_release!(__remaining_22330_local_22840, glam_args)
                __start_22318_local_22834 = glam_release!(__start_22318_local_22834, glam_args)
                _hi_22332 = glam_release!(_hi_22332, glam_args)
                _lo_22331 = glam_release!(_lo_22331, glam_args)
                _remaining_22330 = glam_release!(_remaining_22330, glam_args)
            end
            _condition_22336 = glam_release!(_condition_22336, glam_args)
            __D_reached_22333_alt_22391 = glam_release!(__D_reached_22333_alt_22391, glam_args)
            __active_22364_alt_22408 = glam_release!(__active_22364_alt_22408, glam_args)
            _active_22364 = glam_release!(_active_22364, glam_args)
            _bucket_22329 = glam_release!(_bucket_22329, glam_args)
            _delta_22317 = glam_release!(_delta_22317, glam_args)
            _start_22318 = glam_release!(_start_22318, glam_args)
        else
            _condition_22348 = glam_release!(_condition_22348, glam_args)
            _G_L_22322 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_22325 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_22317_local_22663 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_22319, _G_H_22325, _G_L_22322, _delta_22317, _init_arg_22320, _init_arg_22321, _start_22318, D, ) = kernel_3f5f8456a4774e63bbd6a35c335f454c(_delta_22317, G, _D_bucket_22319, _init_arg_22320, _init_arg_22321, _start_22318, D, _G_L_22322, _G_H_22325, __delta_22317_local_22663, finch_size(G, 0), finch_size(G, 1))
            __delta_22317_local_22663 = glam_release!(__delta_22317_local_22663, glam_args)
            _D_reached_22341 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22320[]) * Int(_init_arg_22321[]))), Int(_init_arg_22321[])), Int(_init_arg_22320[])))
            _init_arg_22320 = glam_release!(_init_arg_22320, glam_args)
            _init_arg_22321 = glam_release!(_init_arg_22321, glam_args)
            __D_reached_22341_nnz_count_22429 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
            _bucket_22337 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_22338 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_22347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, ) = kernel_a2a7cfc76b0644358fbdd642faf341d9(_D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _delta_22317, _start_22318, D, _bucket_22337, _remaining_22338, _condition_22347)
            _remaining_22338 = glam_release!(_remaining_22338, glam_args)
            while _condition_22347[]
                _condition_22347 = glam_release!(_condition_22347, glam_args)
                _lo_22339 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_22340 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_7a136c27f5ee41e78376cd760ee21ae9(_start_22318, _bucket_22337, _delta_22317, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, D, _lo_22339, _hi_22340, _changed_22355)
                while _changed_22355[]
                    _changed_22355 = glam_release!(_changed_22355, glam_args)
                    _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                    _D_prev_22356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __lo_22339_local_24256 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_22340_local_24259 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_5b08e41ac1444fe994c5447d8281febe(D, _lo_22339, _hi_22340, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, _D_prev_22356, _D_bucket_22319, __lo_22339_local_24256, __hi_22340_local_24259, finch_size(D, 0), finch_size(D, 1))
                    __hi_22340_local_24259 = glam_release!(__hi_22340_local_24259, glam_args)
                    __lo_22339_local_24256 = glam_release!(__lo_22339_local_24256, glam_args)
                    _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                    _init_arg_22379 = glam_size(_D_bucket_22319, 0)
                    _init_arg_22380 = glam_size(_D_bucket_22319, 1)
                    __D_bucket_22319_prev_22365 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1), ))
                    (__D_bucket_22319_prev_22365, _D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _init_arg_22379, _init_arg_22380, _lo_22339, _start_22318, D, ) = kernel_b6af492fb90542109abcdff6da55ab86(_D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _init_arg_22379, _init_arg_22380, _lo_22339, _start_22318, D, __D_bucket_22319_prev_22365, finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1))
                    _active_22366 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22379[]) * Int(_init_arg_22380[]))), Int(_init_arg_22380[])), Int(_init_arg_22379[])))
                    _init_arg_22379 = glam_release!(_init_arg_22379, glam_args)
                    _init_arg_22380 = glam_release!(_init_arg_22380, glam_args)
                    __active_22366_nnz_count_22446 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_22366_nnz_count_22446 = glam_release!(__active_22366_nnz_count_22446, glam_args)
                    _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22319, 0), finch_size(_G_L_22322, 1), ))
                    _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __changed_22355_local_24357 = Finch.Scalar{false, Bool}(false)
                    ___D_reached_22341_nnz_count_22429_local_24360 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_22319_prev_22365, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_0c91bdb3418a44cba7520954824f3cca(_D_bucket_22319, _G_L_22322, D, _D_prev_22356, __D_bucket_22319_prev_22365, _G_H_22325, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, _D_reached_22341, _changed_22355, __D_reached_22341_nnz_count_22429, __changed_22355_local_24357, ___D_reached_22341_nnz_count_22429_local_24360, finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1), finch_size(_G_L_22322, 1))
                    ___D_reached_22341_nnz_count_22429_local_24360 = glam_release!(___D_reached_22341_nnz_count_22429_local_24360, glam_args)
                    __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                    __changed_22355_local_24357 = glam_release!(__changed_22355_local_24357, glam_args)
                    _D_prev_22356 = glam_release!(_D_prev_22356, glam_args)
                    _init_arg_22426 = glam_size(_D_reached_22341, 0)
                    _init_arg_22427 = glam_size(_D_reached_22341, 1)
                    __D_reached_22341_alt_22425 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22426[]) * Int(_init_arg_22427[]))), Int(_init_arg_22427[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22426[]) + 1)), zeros(Bool, Int(_init_arg_22426[]) * Int(_init_arg_22427[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22426[])))
                    _init_arg_22426 = glam_release!(_init_arg_22426, glam_args)
                    _init_arg_22427 = glam_release!(_init_arg_22427, glam_args)
                    __D_reached_22341_in_dense_22428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_6c5262ee55134fd9ac04f4a19ad5f3b6(__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_in_dense_22428)
                    _init_arg_22443 = glam_size(_active_22366, 0)
                    _init_arg_22444 = glam_size(_active_22366, 1)
                    __active_22366_alt_22442 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22443[]) * Int(_init_arg_22444[]))), Int(_init_arg_22444[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22443[]) + 1)), zeros(Bool, Int(_init_arg_22443[]) * Int(_init_arg_22444[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22443[])))
                    _init_arg_22443 = glam_release!(_init_arg_22443, glam_args)
                    _init_arg_22444 = glam_release!(_init_arg_22444, glam_args)
                    __active_22366_in_dense_22445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_271815e8f2ea42179d93e58d499a73cb(__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_in_dense_22445)
                    while _changed_22355[]
                        _changed_22355 = glam_release!(_changed_22355, glam_args)
                        _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                        _D_prev_22356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_22339_local_24515 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_22340_local_24518 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_5c15f17d3a41447e8191cbf1cf6259c3(D, _lo_22339, _hi_22340, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, _D_prev_22356, _D_bucket_22319, __lo_22339_local_24515, __hi_22340_local_24518, finch_size(D, 0), finch_size(D, 1))
                        __D_reached_22341_in_dense_22428 = glam_release!(__D_reached_22341_in_dense_22428, glam_args)
                        __active_22366_in_dense_22445 = glam_release!(__active_22366_in_dense_22445, glam_args)
                        __hi_22340_local_24518 = glam_release!(__hi_22340_local_24518, glam_args)
                        __lo_22339_local_24515 = glam_release!(__lo_22339_local_24515, glam_args)
                        __active_22366_size_22448 = glam_size(_active_22366, 0)
                        __active_22366_size_22449 = glam_size(_active_22366, 1)
                        ___active_22366_alt_22442_size_22450 = glam_size(__active_22366_alt_22442, 0)
                        ___active_22366_alt_22442_size_22451 = glam_size(__active_22366_alt_22442, 1)
                        __active_22366_est_22452 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_22366_use_dense_22447 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_d8296a11f42348fab7766b73402184dc(___active_22366_alt_22442_size_22450, ___active_22366_alt_22442_size_22451, __active_22366_size_22448, __active_22366_size_22449, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_est_22452, __active_22366_use_dense_22447)
                        ___active_22366_alt_22442_size_22450 = glam_release!(___active_22366_alt_22442_size_22450, glam_args)
                        ___active_22366_alt_22442_size_22451 = glam_release!(___active_22366_alt_22442_size_22451, glam_args)
                        __active_22366_est_22452 = glam_release!(__active_22366_est_22452, glam_args)
                        __active_22366_size_22448 = glam_release!(__active_22366_size_22448, glam_args)
                        __active_22366_size_22449 = glam_release!(__active_22366_size_22449, glam_args)
                        if __active_22366_use_dense_22447[]
                            _active_22366 = glam_release!(_active_22366, glam_args)
                            _active_22366 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1), ))
                            __active_22366_nnz_count_22446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_22366_nnz_count_22446_local_24673 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_nnz_count_22446, ) = kernel_3789e5eb6dd74624b64085479387caa5(__D_bucket_22319_prev_22365, _D_bucket_22319, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _active_22366, __active_22366_nnz_count_22446, ___active_22366_nnz_count_22446_local_24673, finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1))
                            ___active_22366_nnz_count_22446_local_24673 = glam_release!(___active_22366_nnz_count_22446_local_24673, glam_args)
                            __active_22366_use_dense_22447 = glam_release!(__active_22366_use_dense_22447, glam_args)
                            __active_22366_stored_22453 = glam_nnz(_active_22366, __active_22366_nnz_count_22446, 0)
                            __active_22366_stored_22454 = glam_nnz(_active_22366, __active_22366_nnz_count_22446, 1)
                            __active_22366_nnz_count_22446 = glam_release!(__active_22366_nnz_count_22446, glam_args)
                            __active_22366_size_22455 = glam_size(_active_22366, 0)
                            __active_22366_size_22456 = glam_size(_active_22366, 1)
                            __active_22366_use_dense_22447 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_22366_to_sparse_22457 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_to_sparse_22457, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_10eed507cc2245918c94ee18e85ecf69(__active_22366_stored_22453, __active_22366_stored_22454, __active_22366_size_22455, __active_22366_size_22456, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_use_dense_22447, __active_22366_to_sparse_22457)
                            __active_22366_size_22455 = glam_release!(__active_22366_size_22455, glam_args)
                            __active_22366_size_22456 = glam_release!(__active_22366_size_22456, glam_args)
                            __active_22366_stored_22453 = glam_release!(__active_22366_stored_22453, glam_args)
                            __active_22366_stored_22454 = glam_release!(__active_22366_stored_22454, glam_args)
                            if __active_22366_to_sparse_22457[]
                                __active_22366_to_sparse_22457 = glam_release!(__active_22366_to_sparse_22457, glam_args)
                                __active_22366_alt_22442 = glam_release!(__active_22366_alt_22442, glam_args)
                                __active_22366_alt_22442 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_22366, 0), finch_size(_active_22366, 1), ))
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_78420cb1801e43da82bc07e37088b81e(_active_22366, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_alt_22442, finch_size(_active_22366, 0), finch_size(_active_22366, 1))
                            else
                                __active_22366_to_sparse_22457 = glam_release!(__active_22366_to_sparse_22457, glam_args)
                            end
                        else
                            __active_22366_alt_22442 = glam_release!(__active_22366_alt_22442, glam_args)
                            __active_22366_alt_22442 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1), ))
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_2958cecd022a4f7cb2bc164c375a4517(__D_bucket_22319_prev_22365, _D_bucket_22319, __D_reached_22341_alt_22425, __active_22366_use_dense_22447, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_alt_22442, finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1))
                        end
                        __active_22366_in_dense_22445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, __active_22366_use_dense_22447, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_5e2724af915a44b182ba198e9795c7b3(__active_22366_use_dense_22447, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_in_dense_22445)
                        if __active_22366_use_dense_22447[]
                            __active_22366_use_dense_22447 = glam_release!(__active_22366_use_dense_22447, glam_args)
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_f2774ba1f8e2420b923d591d89de6031(_active_22366, _D_bucket_22319, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, finch_size(_active_22366, 0), finch_size(_active_22366, 1))
                            __D_reached_22341_size_22431 = glam_size(_D_reached_22341, 0)
                            __D_reached_22341_size_22432 = glam_size(_D_reached_22341, 1)
                            ___D_reached_22341_alt_22425_size_22433 = glam_size(__D_reached_22341_alt_22425, 0)
                            ___D_reached_22341_alt_22425_size_22434 = glam_size(__D_reached_22341_alt_22425, 1)
                            __D_reached_22341_est_22435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __D_reached_22341_use_dense_22430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_d14ee4ffe61d4033892a149d5f3189ff(___D_reached_22341_alt_22425_size_22433, ___D_reached_22341_alt_22425_size_22434, __D_reached_22341_size_22431, __D_reached_22341_size_22432, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_est_22435, __D_reached_22341_use_dense_22430)
                            ___D_reached_22341_alt_22425_size_22433 = glam_release!(___D_reached_22341_alt_22425_size_22433, glam_args)
                            ___D_reached_22341_alt_22425_size_22434 = glam_release!(___D_reached_22341_alt_22425_size_22434, glam_args)
                            __D_reached_22341_est_22435 = glam_release!(__D_reached_22341_est_22435, glam_args)
                            __D_reached_22341_size_22431 = glam_release!(__D_reached_22341_size_22431, glam_args)
                            __D_reached_22341_size_22432 = glam_release!(__D_reached_22341_size_22432, glam_args)
                            if __D_reached_22341_use_dense_22430[]
                                _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                                _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22366, 0), finch_size(_G_L_22322, 1), ))
                                __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___D_reached_22341_nnz_count_22429_local_25187 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_c9e0cfee42904e758cfcb819a51e2bcb(_active_22366, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_prev_22356, _G_H_22325, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _D_reached_22341, __D_reached_22341_nnz_count_22429, ___D_reached_22341_nnz_count_22429_local_25187, finch_size(_active_22366, 0), finch_size(_active_22366, 1), finch_size(_G_L_22322, 1))
                                ___D_reached_22341_nnz_count_22429_local_25187 = glam_release!(___D_reached_22341_nnz_count_22429_local_25187, glam_args)
                                __D_reached_22341_use_dense_22430 = glam_release!(__D_reached_22341_use_dense_22430, glam_args)
                                __D_reached_22341_stored_22436 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 0)
                                __D_reached_22341_stored_22437 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 1)
                                __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                                __D_reached_22341_size_22438 = glam_size(_D_reached_22341, 0)
                                __D_reached_22341_size_22439 = glam_size(_D_reached_22341, 1)
                                __D_reached_22341_use_dense_22430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __D_reached_22341_to_sparse_22440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_to_sparse_22440, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_b1e9e4519b7a4de8b67ab536623d0a6a(__D_reached_22341_stored_22436, __D_reached_22341_stored_22437, __D_reached_22341_size_22438, __D_reached_22341_size_22439, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_use_dense_22430, __D_reached_22341_to_sparse_22440)
                                __D_reached_22341_size_22438 = glam_release!(__D_reached_22341_size_22438, glam_args)
                                __D_reached_22341_size_22439 = glam_release!(__D_reached_22341_size_22439, glam_args)
                                __D_reached_22341_stored_22436 = glam_release!(__D_reached_22341_stored_22436, glam_args)
                                __D_reached_22341_stored_22437 = glam_release!(__D_reached_22341_stored_22437, glam_args)
                                if __D_reached_22341_to_sparse_22440[]
                                    __D_reached_22341_to_sparse_22440 = glam_release!(__D_reached_22341_to_sparse_22440, glam_args)
                                    __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                                    __D_reached_22341_alt_22425 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1), ))
                                    (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_a3cfc8596c76461a899217d2f8ca4dbb(_D_reached_22341, __D_bucket_22319_prev_22365, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22425, finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1))
                                else
                                    __D_reached_22341_to_sparse_22440 = glam_release!(__D_reached_22341_to_sparse_22440, glam_args)
                                end
                            else
                                __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                                __D_reached_22341_alt_22425 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_22366, 0), finch_size(_G_L_22322, 1), ))
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_a1c4f2841d5f4d019fcadb6126ef529b(_active_22366, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_prev_22356, _D_reached_22341, _G_H_22325, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22425, finch_size(_active_22366, 0), finch_size(_active_22366, 1), finch_size(_G_L_22322, 1))
                            end
                        else
                            __active_22366_use_dense_22447 = glam_release!(__active_22366_use_dense_22447, glam_args)
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_9360214de74e4474bbaa81d51c765045(__active_22366_alt_22442, _D_bucket_22319, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_in_dense_22445, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, finch_size(__active_22366_alt_22442, 0), finch_size(__active_22366_alt_22442, 1))
                            __D_reached_22341_size_22431 = glam_size(_D_reached_22341, 0)
                            __D_reached_22341_size_22432 = glam_size(_D_reached_22341, 1)
                            ___D_reached_22341_alt_22425_size_22433 = glam_size(__D_reached_22341_alt_22425, 0)
                            ___D_reached_22341_alt_22425_size_22434 = glam_size(__D_reached_22341_alt_22425, 1)
                            __D_reached_22341_est_22435 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __D_reached_22341_use_dense_22430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_d14ee4ffe61d4033892a149d5f3189ff(___D_reached_22341_alt_22425_size_22433, ___D_reached_22341_alt_22425_size_22434, __D_reached_22341_size_22431, __D_reached_22341_size_22432, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_est_22435, __D_reached_22341_use_dense_22430)
                            ___D_reached_22341_alt_22425_size_22433 = glam_release!(___D_reached_22341_alt_22425_size_22433, glam_args)
                            ___D_reached_22341_alt_22425_size_22434 = glam_release!(___D_reached_22341_alt_22425_size_22434, glam_args)
                            __D_reached_22341_est_22435 = glam_release!(__D_reached_22341_est_22435, glam_args)
                            __D_reached_22341_size_22431 = glam_release!(__D_reached_22341_size_22431, glam_args)
                            __D_reached_22341_size_22432 = glam_release!(__D_reached_22341_size_22432, glam_args)
                            if __D_reached_22341_use_dense_22430[]
                                _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                                _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22366_alt_22442, 0), finch_size(_G_L_22322, 1), ))
                                __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___D_reached_22341_nnz_count_22429_local_25490 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_20f506ed46854574851ef459a7a7b16d(__active_22366_alt_22442, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_in_dense_22445, _D_prev_22356, _G_H_22325, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _D_reached_22341, __D_reached_22341_nnz_count_22429, ___D_reached_22341_nnz_count_22429_local_25490, finch_size(__active_22366_alt_22442, 0), finch_size(__active_22366_alt_22442, 1), finch_size(_G_L_22322, 1))
                                ___D_reached_22341_nnz_count_22429_local_25490 = glam_release!(___D_reached_22341_nnz_count_22429_local_25490, glam_args)
                                __D_reached_22341_use_dense_22430 = glam_release!(__D_reached_22341_use_dense_22430, glam_args)
                                __D_reached_22341_stored_22436 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 0)
                                __D_reached_22341_stored_22437 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 1)
                                __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                                __D_reached_22341_size_22438 = glam_size(_D_reached_22341, 0)
                                __D_reached_22341_size_22439 = glam_size(_D_reached_22341, 1)
                                __D_reached_22341_use_dense_22430 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __D_reached_22341_to_sparse_22440 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_to_sparse_22440, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_b1e9e4519b7a4de8b67ab536623d0a6a(__D_reached_22341_stored_22436, __D_reached_22341_stored_22437, __D_reached_22341_size_22438, __D_reached_22341_size_22439, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_use_dense_22430, __D_reached_22341_to_sparse_22440)
                                __D_reached_22341_size_22438 = glam_release!(__D_reached_22341_size_22438, glam_args)
                                __D_reached_22341_size_22439 = glam_release!(__D_reached_22341_size_22439, glam_args)
                                __D_reached_22341_stored_22436 = glam_release!(__D_reached_22341_stored_22436, glam_args)
                                __D_reached_22341_stored_22437 = glam_release!(__D_reached_22341_stored_22437, glam_args)
                                if __D_reached_22341_to_sparse_22440[]
                                    __D_reached_22341_to_sparse_22440 = glam_release!(__D_reached_22341_to_sparse_22440, glam_args)
                                    __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                                    __D_reached_22341_alt_22425 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1), ))
                                    (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_a3cfc8596c76461a899217d2f8ca4dbb(_D_reached_22341, __D_bucket_22319_prev_22365, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22425, finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1))
                                else
                                    __D_reached_22341_to_sparse_22440 = glam_release!(__D_reached_22341_to_sparse_22440, glam_args)
                                end
                            else
                                __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                                __D_reached_22341_alt_22425 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__active_22366_alt_22442, 0), finch_size(_G_L_22322, 1), ))
                                (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_8e5e80994c7a48ac973cc57f1a9ad23f(__active_22366_alt_22442, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_reached_22341_use_dense_22430, __active_22366_in_dense_22445, _D_prev_22356, _D_reached_22341, _G_H_22325, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22425, finch_size(__active_22366_alt_22442, 0), finch_size(__active_22366_alt_22442, 1), finch_size(_G_L_22322, 1))
                            end
                        end
                        __D_reached_22341_in_dense_22428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __D_reached_22341_use_dense_22430, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_19d8e8ab0a2646079591b3a576c558db(__D_reached_22341_use_dense_22430, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_in_dense_22428)
                        if __D_reached_22341_use_dense_22430[]
                            __D_reached_22341_use_dense_22430 = glam_release!(__D_reached_22341_use_dense_22430, glam_args)
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_91617ecccc63439cab1107737a3a7476(D, _D_reached_22341, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, finch_size(D, 0), finch_size(D, 1))
                        else
                            __D_reached_22341_use_dense_22430 = glam_release!(__D_reached_22341_use_dense_22430, glam_args)
                            (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_b0646ae9f04f4cb08abf1be2766f0e66(D, __D_reached_22341_alt_22425, __D_bucket_22319_prev_22365, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, finch_size(D, 0), finch_size(D, 1))
                        end
                        _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_22355_local_25840 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_cee9129b4f5843e1af685686a5d910be(D, _D_prev_22356, __D_bucket_22319_prev_22365, __D_reached_22341_alt_22425, __D_reached_22341_in_dense_22428, __active_22366_alt_22442, __active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, _changed_22355, __changed_22355_local_25840, finch_size(D, 0), finch_size(D, 1))
                        __changed_22355_local_25840 = glam_release!(__changed_22355_local_25840, glam_args)
                        _D_prev_22356 = glam_release!(_D_prev_22356, glam_args)
                    end
                    _changed_22355 = glam_release!(_changed_22355, glam_args)
                    __D_reached_22341_in_alt_22441 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_reached_22341_alt_22425, __D_reached_22341_in_alt_22441, __active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_28c2f88d42064e47bfeda4d513910c20(__D_reached_22341_in_dense_22428, __D_reached_22341_alt_22425, __active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_22341_in_alt_22441)
                    __D_bucket_22319_prev_22365 = glam_release!(__D_bucket_22319_prev_22365, glam_args)
                    __D_reached_22341_in_dense_22428 = glam_release!(__D_reached_22341_in_dense_22428, glam_args)
                    __active_22366_alt_22442 = glam_release!(__active_22366_alt_22442, glam_args)
                    _active_22366 = glam_release!(_active_22366, glam_args)
                    _hi_22340 = glam_release!(_hi_22340, glam_args)
                    _lo_22339 = glam_release!(_lo_22339, glam_args)
                    if __D_reached_22341_in_alt_22441[]
                        __D_reached_22341_in_alt_22441 = glam_release!(__D_reached_22341_in_alt_22441, glam_args)
                        _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                        _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_22341_alt_22425, 0), finch_size(__D_reached_22341_alt_22425, 1), ))
                        __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___D_reached_22341_nnz_count_22429_local_25879 = Finch.Scalar{0, Int64}(0)
                        (__active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_af6ba9765cee47f491c7d7bc653808a3(__D_reached_22341_alt_22425, __active_22366_in_dense_22445, _D_bucket_22319, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, _D_reached_22341, __D_reached_22341_nnz_count_22429, ___D_reached_22341_nnz_count_22429_local_25879, finch_size(__D_reached_22341_alt_22425, 0), finch_size(__D_reached_22341_alt_22425, 1))
                        ___D_reached_22341_nnz_count_22429_local_25879 = glam_release!(___D_reached_22341_nnz_count_22429_local_25879, glam_args)
                        __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                        __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                    else
                        __D_reached_22341_in_alt_22441 = glam_release!(__D_reached_22341_in_alt_22441, glam_args)
                        __D_reached_22341_alt_22425 = glam_release!(__D_reached_22341_alt_22425, glam_args)
                    end
                    __active_22366_in_alt_22458 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22366_in_alt_22458, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_14d46bef9ad1464f858b90990b3f0e84(__active_22366_in_dense_22445, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _start_22318, D, __active_22366_in_alt_22458)
                    __active_22366_in_dense_22445 = glam_release!(__active_22366_in_dense_22445, glam_args)
                    if __active_22366_in_alt_22458[]
                        __active_22366_in_alt_22458 = glam_release!(__active_22366_in_alt_22458, glam_args)
                    else
                        __active_22366_in_alt_22458 = glam_release!(__active_22366_in_alt_22458, glam_args)
                    end
                    break
                end
                _changed_22355 = glam_release!(_changed_22355, glam_args)
                _init_arg_22383 = glam_size(_D_bucket_22319, 0)
                _hi_22340 = glam_release!(_hi_22340, glam_args)
                _lo_22339 = glam_release!(_lo_22339, glam_args)
                _init_arg_22384 = glam_size(_D_bucket_22319, 1)
                __D_bucket_22319_prev_22367 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1), ))
                (__D_bucket_22319_prev_22367, _D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _init_arg_22383, _init_arg_22384, _start_22318, D, ) = kernel_6c26c58e8a3b432fb63dbeac7eefe7a2(_D_bucket_22319, _D_reached_22341, _G_H_22325, _G_L_22322, _bucket_22337, _delta_22317, _init_arg_22383, _init_arg_22384, _start_22318, D, __D_bucket_22319_prev_22367, finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1))
                _active_22368 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22383[]) * Int(_init_arg_22384[]))), Int(_init_arg_22384[])), Int(_init_arg_22383[])))
                __active_22368_nnz_count_22512 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_22368_nnz_count_22512 = glam_release!(__active_22368_nnz_count_22512, glam_args)
                _D_reached_heavy_22344 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_22319, 0), finch_size(_G_H_22325, 1), ))
                _remaining_22338 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_22347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_reached_heavy_22344_nnz_count_22495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __bucket_22337_local_26005 = Finch.Scalar{0, Int64}(0)
                __start_22318_local_26008 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_22317_local_26011 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_22338_local_26014 = Finch.Scalar{0, Int64}(0)
                ___D_reached_heavy_22344_nnz_count_22495_local_26017 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_22319_prev_22367, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _init_arg_22383, _init_arg_22384, _start_22318, D, __D_reached_heavy_22344_nnz_count_22495, ) = kernel_cb0705f010d8485db92d89ccc3b41ec9(_D_bucket_22319, _G_H_22325, D, _bucket_22337, _start_22318, _delta_22317, __D_bucket_22319_prev_22367, _D_reached_22341, _G_L_22322, _active_22368, _init_arg_22383, _init_arg_22384, _D_reached_heavy_22344, _remaining_22338, _condition_22347, __D_reached_heavy_22344_nnz_count_22495, __bucket_22337_local_26005, __start_22318_local_26008, __delta_22317_local_26011, __remaining_22338_local_26014, ___D_reached_heavy_22344_nnz_count_22495_local_26017, finch_size(_D_bucket_22319, 0), finch_size(_D_bucket_22319, 1), finch_size(_G_H_22325, 1))
                ___D_reached_heavy_22344_nnz_count_22495_local_26017 = glam_release!(___D_reached_heavy_22344_nnz_count_22495_local_26017, glam_args)
                __D_reached_heavy_22344_nnz_count_22495 = glam_release!(__D_reached_heavy_22344_nnz_count_22495, glam_args)
                __bucket_22337_local_26005 = glam_release!(__bucket_22337_local_26005, glam_args)
                __delta_22317_local_26011 = glam_release!(__delta_22317_local_26011, glam_args)
                __remaining_22338_local_26014 = glam_release!(__remaining_22338_local_26014, glam_args)
                __start_22318_local_26008 = glam_release!(__start_22318_local_26008, glam_args)
                _remaining_22338 = glam_release!(_remaining_22338, glam_args)
                _active_22366 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22383[]) * Int(_init_arg_22384[]))), Int(_init_arg_22384[])), Int(_init_arg_22383[])))
                _init_arg_22383 = glam_release!(_init_arg_22383, glam_args)
                _init_arg_22384 = glam_release!(_init_arg_22384, glam_args)
                __active_22366_nnz_count_22446 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_22366_nnz_count_22446 = glam_release!(__active_22366_nnz_count_22446, glam_args)
                _init_arg_22492 = glam_size(_D_reached_heavy_22344, 0)
                _init_arg_22493 = glam_size(_D_reached_heavy_22344, 1)
                __D_reached_heavy_22344_alt_22491 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22492[]) * Int(_init_arg_22493[]))), Int(_init_arg_22493[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22492[]) + 1)), zeros(Bool, Int(_init_arg_22492[]) * Int(_init_arg_22493[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22492[])))
                _init_arg_22492 = glam_release!(_init_arg_22492, glam_args)
                _init_arg_22493 = glam_release!(_init_arg_22493, glam_args)
                __D_reached_heavy_22344_in_dense_22494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_22319_prev_22367, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, ) = kernel_20d3b87279574145b6d160e24bdf8ddd(__D_bucket_22319_prev_22367, __D_reached_heavy_22344_alt_22491, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, __D_reached_heavy_22344_in_dense_22494)
                _init_arg_22509 = glam_size(_active_22368, 0)
                _init_arg_22510 = glam_size(_active_22368, 1)
                __active_22368_alt_22508 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22509[]) * Int(_init_arg_22510[]))), Int(_init_arg_22510[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22509[]) + 1)), zeros(Bool, Int(_init_arg_22509[]) * Int(_init_arg_22510[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22509[])))
                _init_arg_22509 = glam_release!(_init_arg_22509, glam_args)
                _init_arg_22510 = glam_release!(_init_arg_22510, glam_args)
                __active_22368_in_dense_22511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_22319_prev_22367, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, ) = kernel_095c7b6fdeb64b22ad065f82f7aeda9c(__D_bucket_22319_prev_22367, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22368_alt_22508, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, __active_22368_in_dense_22511)
                _init_arg_22460 = glam_size(_D_reached_22341, 0)
                _init_arg_22461 = glam_size(_D_reached_22341, 1)
                _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                __D_reached_22341_alt_22459 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22460[]) * Int(_init_arg_22461[]))), Int(_init_arg_22461[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22460[]) + 1)), zeros(Bool, Int(_init_arg_22460[]) * Int(_init_arg_22461[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22460[])))
                _init_arg_22460 = glam_release!(_init_arg_22460, glam_args)
                _init_arg_22461 = glam_release!(_init_arg_22461, glam_args)
                _init_arg_22476 = glam_size(_active_22366, 0)
                _init_arg_22477 = glam_size(_active_22366, 1)
                __active_22366_alt_22475 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22476[]) * Int(_init_arg_22477[]))), Int(_init_arg_22477[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22476[]) + 1)), zeros(Bool, Int(_init_arg_22476[]) * Int(_init_arg_22477[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22476[])))
                _init_arg_22476 = glam_release!(_init_arg_22476, glam_args)
                _init_arg_22477 = glam_release!(_init_arg_22477, glam_args)
                while _condition_22347[]
                    _condition_22347 = glam_release!(_condition_22347, glam_args)
                    _lo_22339 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_22340 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_3bf3594a35b149959c8c8006fd254b5e(_start_22318, _bucket_22337, _delta_22317, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, D, _lo_22339, _hi_22340, _changed_22355)
                    __D_reached_heavy_22344_in_dense_22494 = glam_release!(__D_reached_heavy_22344_in_dense_22494, glam_args)
                    __active_22368_in_dense_22511 = glam_release!(__active_22368_in_dense_22511, glam_args)
                    while _changed_22355[]
                        _changed_22355 = glam_release!(_changed_22355, glam_args)
                        _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                        _D_prev_22356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_22319_prev_22365 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_reached_22341_in_dense_22462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_22366_in_dense_22478 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __lo_22339_local_26289 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_22340_local_26292 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_22355_local_26295 = Finch.Scalar{false, Bool}(false)
                        ___D_reached_22341_nnz_count_22429_local_26298 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_59ef2510a3814a1b8de3f8f5c3c6a469(D, _lo_22339, _hi_22340, _G_L_22322, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_reached_heavy_22344, _G_H_22325, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, _D_prev_22356, _D_bucket_22319, __D_bucket_22319_prev_22365, _D_reached_22341, _changed_22355, __D_reached_22341_in_dense_22462, __active_22366_in_dense_22478, __D_reached_22341_nnz_count_22429, __lo_22339_local_26289, __hi_22340_local_26292, __changed_22355_local_26295, ___D_reached_22341_nnz_count_22429_local_26298, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_22341_nnz_count_22429_local_26298 = glam_release!(___D_reached_22341_nnz_count_22429_local_26298, glam_args)
                        __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                        __changed_22355_local_26295 = glam_release!(__changed_22355_local_26295, glam_args)
                        __hi_22340_local_26292 = glam_release!(__hi_22340_local_26292, glam_args)
                        __lo_22339_local_26289 = glam_release!(__lo_22339_local_26289, glam_args)
                        _D_prev_22356 = glam_release!(_D_prev_22356, glam_args)
                        while _changed_22355[]
                            _changed_22355 = glam_release!(_changed_22355, glam_args)
                            _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                            _D_prev_22356 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_22319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            __lo_22339_local_26375 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_22340_local_26378 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_8d5a3ee8634d470bab01ae722d0699f3(D, _lo_22339, _hi_22340, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, _D_prev_22356, _D_bucket_22319, __lo_22339_local_26375, __hi_22340_local_26378, finch_size(D, 0), finch_size(D, 1))
                            __D_reached_22341_in_dense_22462 = glam_release!(__D_reached_22341_in_dense_22462, glam_args)
                            __active_22366_in_dense_22478 = glam_release!(__active_22366_in_dense_22478, glam_args)
                            __hi_22340_local_26378 = glam_release!(__hi_22340_local_26378, glam_args)
                            __lo_22339_local_26375 = glam_release!(__lo_22339_local_26375, glam_args)
                            __active_22366_size_22480 = glam_size(_active_22366, 0)
                            __active_22366_size_22481 = glam_size(_active_22366, 1)
                            ___active_22366_alt_22475_size_22482 = glam_size(__active_22366_alt_22475, 0)
                            ___active_22366_alt_22475_size_22483 = glam_size(__active_22366_alt_22475, 1)
                            __active_22366_est_22484 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_22366_use_dense_22479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_d6e80cd8fe6a48e4b59dc49e6b5ab5c6(___active_22366_alt_22475_size_22482, ___active_22366_alt_22475_size_22483, __active_22366_size_22480, __active_22366_size_22481, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_est_22484, __active_22366_use_dense_22479)
                            ___active_22366_alt_22475_size_22482 = glam_release!(___active_22366_alt_22475_size_22482, glam_args)
                            ___active_22366_alt_22475_size_22483 = glam_release!(___active_22366_alt_22475_size_22483, glam_args)
                            __active_22366_est_22484 = glam_release!(__active_22366_est_22484, glam_args)
                            __active_22366_size_22480 = glam_release!(__active_22366_size_22480, glam_args)
                            __active_22366_size_22481 = glam_release!(__active_22366_size_22481, glam_args)
                            if __active_22366_use_dense_22479[]
                                _active_22366 = glam_release!(_active_22366, glam_args)
                                _active_22366 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1), ))
                                __active_22366_nnz_count_22446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___active_22366_nnz_count_22446_local_26597 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_nnz_count_22446, ) = kernel_6bbcf0d57d84420d988bd860b74c4e7c(__D_bucket_22319_prev_22365, _D_bucket_22319, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _active_22366, __active_22366_nnz_count_22446, ___active_22366_nnz_count_22446_local_26597, finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1))
                                ___active_22366_nnz_count_22446_local_26597 = glam_release!(___active_22366_nnz_count_22446_local_26597, glam_args)
                                __active_22366_use_dense_22479 = glam_release!(__active_22366_use_dense_22479, glam_args)
                                __active_22366_stored_22485 = glam_nnz(_active_22366, __active_22366_nnz_count_22446, 0)
                                __active_22366_stored_22486 = glam_nnz(_active_22366, __active_22366_nnz_count_22446, 1)
                                __active_22366_nnz_count_22446 = glam_release!(__active_22366_nnz_count_22446, glam_args)
                                __active_22366_size_22487 = glam_size(_active_22366, 0)
                                __active_22366_size_22488 = glam_size(_active_22366, 1)
                                __active_22366_use_dense_22479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_22366_to_sparse_22489 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_to_sparse_22489, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_cef88f485c5041f39e51a74080448a41(__active_22366_stored_22485, __active_22366_stored_22486, __active_22366_size_22487, __active_22366_size_22488, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_use_dense_22479, __active_22366_to_sparse_22489)
                                __active_22366_size_22487 = glam_release!(__active_22366_size_22487, glam_args)
                                __active_22366_size_22488 = glam_release!(__active_22366_size_22488, glam_args)
                                __active_22366_stored_22485 = glam_release!(__active_22366_stored_22485, glam_args)
                                __active_22366_stored_22486 = glam_release!(__active_22366_stored_22486, glam_args)
                                if __active_22366_to_sparse_22489[]
                                    __active_22366_to_sparse_22489 = glam_release!(__active_22366_to_sparse_22489, glam_args)
                                    __active_22366_alt_22475 = glam_release!(__active_22366_alt_22475, glam_args)
                                    __active_22366_alt_22475 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_22366, 0), finch_size(_active_22366, 1), ))
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_e21450ef237d45f0b0f772060cf86c2e(_active_22366, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_alt_22475, finch_size(_active_22366, 0), finch_size(_active_22366, 1))
                                else
                                    __active_22366_to_sparse_22489 = glam_release!(__active_22366_to_sparse_22489, glam_args)
                                end
                            else
                                __active_22366_alt_22475 = glam_release!(__active_22366_alt_22475, glam_args)
                                __active_22366_alt_22475 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1), ))
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_7b0b241116c74842b6a571b66b0a0870(__D_bucket_22319_prev_22365, _D_bucket_22319, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_alt_22475, finch_size(__D_bucket_22319_prev_22365, 0), finch_size(__D_bucket_22319_prev_22365, 1))
                            end
                            __active_22366_in_dense_22478 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22366_use_dense_22479, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_b9378d72d0814ee3a92c2d35345271bb(__active_22366_use_dense_22479, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __active_22366_in_dense_22478)
                            if __active_22366_use_dense_22479[]
                                __active_22366_use_dense_22479 = glam_release!(__active_22366_use_dense_22479, glam_args)
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_4b26e46c63824eae995b2c9139bc596c(_active_22366, _D_bucket_22319, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, finch_size(_active_22366, 0), finch_size(_active_22366, 1))
                                __D_reached_22341_size_22464 = glam_size(_D_reached_22341, 0)
                                __D_reached_22341_size_22465 = glam_size(_D_reached_22341, 1)
                                ___D_reached_22341_alt_22459_size_22466 = glam_size(__D_reached_22341_alt_22459, 0)
                                ___D_reached_22341_alt_22459_size_22467 = glam_size(__D_reached_22341_alt_22459, 1)
                                __D_reached_22341_est_22468 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __D_reached_22341_use_dense_22463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_4ea7edacf3184c3b9d18e8995d113dfe(___D_reached_22341_alt_22459_size_22466, ___D_reached_22341_alt_22459_size_22467, __D_reached_22341_size_22464, __D_reached_22341_size_22465, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_est_22468, __D_reached_22341_use_dense_22463)
                                ___D_reached_22341_alt_22459_size_22466 = glam_release!(___D_reached_22341_alt_22459_size_22466, glam_args)
                                ___D_reached_22341_alt_22459_size_22467 = glam_release!(___D_reached_22341_alt_22459_size_22467, glam_args)
                                __D_reached_22341_est_22468 = glam_release!(__D_reached_22341_est_22468, glam_args)
                                __D_reached_22341_size_22464 = glam_release!(__D_reached_22341_size_22464, glam_args)
                                __D_reached_22341_size_22465 = glam_release!(__D_reached_22341_size_22465, glam_args)
                                if __D_reached_22341_use_dense_22463[]
                                    _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                                    _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22366, 0), finch_size(_G_L_22322, 1), ))
                                    __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    ___D_reached_22341_nnz_count_22429_local_27291 = Finch.Scalar{0, Int64}(0)
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_9de9ba766d584f3e897bb39244fd0446(_active_22366, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_heavy_22344, _G_H_22325, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _D_reached_22341, __D_reached_22341_nnz_count_22429, ___D_reached_22341_nnz_count_22429_local_27291, finch_size(_active_22366, 0), finch_size(_active_22366, 1), finch_size(_G_L_22322, 1))
                                    ___D_reached_22341_nnz_count_22429_local_27291 = glam_release!(___D_reached_22341_nnz_count_22429_local_27291, glam_args)
                                    __D_reached_22341_use_dense_22463 = glam_release!(__D_reached_22341_use_dense_22463, glam_args)
                                    __D_reached_22341_stored_22469 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 0)
                                    __D_reached_22341_stored_22470 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 1)
                                    __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                                    __D_reached_22341_size_22471 = glam_size(_D_reached_22341, 0)
                                    __D_reached_22341_size_22472 = glam_size(_D_reached_22341, 1)
                                    __D_reached_22341_use_dense_22463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __D_reached_22341_to_sparse_22473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_to_sparse_22473, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_bff3f673cec3476bb73433ab2f0f658f(__D_reached_22341_stored_22469, __D_reached_22341_stored_22470, __D_reached_22341_size_22471, __D_reached_22341_size_22472, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_use_dense_22463, __D_reached_22341_to_sparse_22473)
                                    __D_reached_22341_size_22471 = glam_release!(__D_reached_22341_size_22471, glam_args)
                                    __D_reached_22341_size_22472 = glam_release!(__D_reached_22341_size_22472, glam_args)
                                    __D_reached_22341_stored_22469 = glam_release!(__D_reached_22341_stored_22469, glam_args)
                                    __D_reached_22341_stored_22470 = glam_release!(__D_reached_22341_stored_22470, glam_args)
                                    if __D_reached_22341_to_sparse_22473[]
                                        __D_reached_22341_to_sparse_22473 = glam_release!(__D_reached_22341_to_sparse_22473, glam_args)
                                        __D_reached_22341_alt_22459 = glam_release!(__D_reached_22341_alt_22459, glam_args)
                                        __D_reached_22341_alt_22459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1), ))
                                        (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_2fcf01b6098f4fffae2b23260f4f8640(_D_reached_22341, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22459, finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1))
                                    else
                                        __D_reached_22341_to_sparse_22473 = glam_release!(__D_reached_22341_to_sparse_22473, glam_args)
                                    end
                                else
                                    __D_reached_22341_alt_22459 = glam_release!(__D_reached_22341_alt_22459, glam_args)
                                    __D_reached_22341_alt_22459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_22366, 0), finch_size(_G_L_22322, 1), ))
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_55b3feaa763942c6a2c8fef35c9cc9a1(_active_22366, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22459, finch_size(_active_22366, 0), finch_size(_active_22366, 1), finch_size(_G_L_22322, 1))
                                end
                            else
                                __active_22366_use_dense_22479 = glam_release!(__active_22366_use_dense_22479, glam_args)
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_09712b71a54e42a887dd7c81576edddc(__active_22366_alt_22475, _D_bucket_22319, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, finch_size(__active_22366_alt_22475, 0), finch_size(__active_22366_alt_22475, 1))
                                __D_reached_22341_size_22464 = glam_size(_D_reached_22341, 0)
                                __D_reached_22341_size_22465 = glam_size(_D_reached_22341, 1)
                                ___D_reached_22341_alt_22459_size_22466 = glam_size(__D_reached_22341_alt_22459, 0)
                                ___D_reached_22341_alt_22459_size_22467 = glam_size(__D_reached_22341_alt_22459, 1)
                                __D_reached_22341_est_22468 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                __D_reached_22341_use_dense_22463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_4ea7edacf3184c3b9d18e8995d113dfe(___D_reached_22341_alt_22459_size_22466, ___D_reached_22341_alt_22459_size_22467, __D_reached_22341_size_22464, __D_reached_22341_size_22465, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_est_22468, __D_reached_22341_use_dense_22463)
                                ___D_reached_22341_alt_22459_size_22466 = glam_release!(___D_reached_22341_alt_22459_size_22466, glam_args)
                                ___D_reached_22341_alt_22459_size_22467 = glam_release!(___D_reached_22341_alt_22459_size_22467, glam_args)
                                __D_reached_22341_est_22468 = glam_release!(__D_reached_22341_est_22468, glam_args)
                                __D_reached_22341_size_22464 = glam_release!(__D_reached_22341_size_22464, glam_args)
                                __D_reached_22341_size_22465 = glam_release!(__D_reached_22341_size_22465, glam_args)
                                if __D_reached_22341_use_dense_22463[]
                                    _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                                    _D_reached_22341 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22366_alt_22475, 0), finch_size(_G_L_22322, 1), ))
                                    __D_reached_22341_nnz_count_22429 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                    ___D_reached_22341_nnz_count_22429_local_27694 = Finch.Scalar{0, Int64}(0)
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_nnz_count_22429, ) = kernel_ae1a08d6e011485997605efbec3c20f0(__active_22366_alt_22475, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_heavy_22344, _G_H_22325, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, _D_reached_22341, __D_reached_22341_nnz_count_22429, ___D_reached_22341_nnz_count_22429_local_27694, finch_size(__active_22366_alt_22475, 0), finch_size(__active_22366_alt_22475, 1), finch_size(_G_L_22322, 1))
                                    ___D_reached_22341_nnz_count_22429_local_27694 = glam_release!(___D_reached_22341_nnz_count_22429_local_27694, glam_args)
                                    __D_reached_22341_use_dense_22463 = glam_release!(__D_reached_22341_use_dense_22463, glam_args)
                                    __D_reached_22341_stored_22469 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 0)
                                    __D_reached_22341_stored_22470 = glam_nnz(_D_reached_22341, __D_reached_22341_nnz_count_22429, 1)
                                    __D_reached_22341_nnz_count_22429 = glam_release!(__D_reached_22341_nnz_count_22429, glam_args)
                                    __D_reached_22341_size_22471 = glam_size(_D_reached_22341, 0)
                                    __D_reached_22341_size_22472 = glam_size(_D_reached_22341, 1)
                                    __D_reached_22341_use_dense_22463 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    __D_reached_22341_to_sparse_22473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_to_sparse_22473, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_bff3f673cec3476bb73433ab2f0f658f(__D_reached_22341_stored_22469, __D_reached_22341_stored_22470, __D_reached_22341_size_22471, __D_reached_22341_size_22472, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_use_dense_22463, __D_reached_22341_to_sparse_22473)
                                    __D_reached_22341_size_22471 = glam_release!(__D_reached_22341_size_22471, glam_args)
                                    __D_reached_22341_size_22472 = glam_release!(__D_reached_22341_size_22472, glam_args)
                                    __D_reached_22341_stored_22469 = glam_release!(__D_reached_22341_stored_22469, glam_args)
                                    __D_reached_22341_stored_22470 = glam_release!(__D_reached_22341_stored_22470, glam_args)
                                    if __D_reached_22341_to_sparse_22473[]
                                        __D_reached_22341_to_sparse_22473 = glam_release!(__D_reached_22341_to_sparse_22473, glam_args)
                                        __D_reached_22341_alt_22459 = glam_release!(__D_reached_22341_alt_22459, glam_args)
                                        __D_reached_22341_alt_22459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1), ))
                                        (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_2fcf01b6098f4fffae2b23260f4f8640(_D_reached_22341, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22459, finch_size(_D_reached_22341, 0), finch_size(_D_reached_22341, 1))
                                    else
                                        __D_reached_22341_to_sparse_22473 = glam_release!(__D_reached_22341_to_sparse_22473, glam_args)
                                    end
                                else
                                    __D_reached_22341_alt_22459 = glam_release!(__D_reached_22341_alt_22459, glam_args)
                                    __D_reached_22341_alt_22459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__active_22366_alt_22475, 0), finch_size(_G_L_22322, 1), ))
                                    (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_b3199bb2a86a4abb91b3e9dba394398f(__active_22366_alt_22475, _D_bucket_22319, _G_L_22322, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_alt_22459, finch_size(__active_22366_alt_22475, 0), finch_size(__active_22366_alt_22475, 1), finch_size(_G_L_22322, 1))
                                end
                            end
                            __D_reached_22341_in_dense_22462 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_22341_use_dense_22463, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_fe1f3487e0ee4702acc9d7c0018bba42(__D_reached_22341_use_dense_22463, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, __D_reached_22341_in_dense_22462)
                            if __D_reached_22341_use_dense_22463[]
                                __D_reached_22341_use_dense_22463 = glam_release!(__D_reached_22341_use_dense_22463, glam_args)
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_11363199411c4ea5a1f0d87ab37d6f14(D, _D_reached_22341, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, finch_size(D, 0), finch_size(D, 1))
                            else
                                __D_reached_22341_use_dense_22463 = glam_release!(__D_reached_22341_use_dense_22463, glam_args)
                                (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_94b2f5862c3441e8a5c29bf7b39cdac0(D, __D_reached_22341_alt_22459, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_prev_22356, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, finch_size(D, 0), finch_size(D, 1))
                            end
                            _changed_22355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __changed_22355_local_28164 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _changed_22355, _delta_22317, _hi_22340, _lo_22339, _start_22318, D, ) = kernel_9b140dc70a2041728116eb6ad93b49fe(D, _D_prev_22356, __D_bucket_22319_prev_22365, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_dense_22462, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_reached_22341, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _hi_22340, _lo_22339, _start_22318, _changed_22355, __changed_22355_local_28164, finch_size(D, 0), finch_size(D, 1))
                            __changed_22355_local_28164 = glam_release!(__changed_22355_local_28164, glam_args)
                            _D_prev_22356 = glam_release!(_D_prev_22356, glam_args)
                        end
                        _changed_22355 = glam_release!(_changed_22355, glam_args)
                        __D_reached_22341_in_alt_22474 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_22341_in_alt_22474, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_c96c0e81c150400b979acb2048623e3c(__D_reached_22341_in_dense_22462, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_dense_22478, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_22341_in_alt_22474)
                        __D_bucket_22319_prev_22365 = glam_release!(__D_bucket_22319_prev_22365, glam_args)
                        __D_reached_22341_in_dense_22462 = glam_release!(__D_reached_22341_in_dense_22462, glam_args)
                        _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
                        _hi_22340 = glam_release!(_hi_22340, glam_args)
                        _lo_22339 = glam_release!(_lo_22339, glam_args)
                        if __D_reached_22341_in_alt_22474[]
                            __D_reached_22341_in_alt_22474 = glam_release!(__D_reached_22341_in_alt_22474, glam_args)
                        else
                            __D_reached_22341_in_alt_22474 = glam_release!(__D_reached_22341_in_alt_22474, glam_args)
                        end
                        __active_22366_in_alt_22490 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22366_in_alt_22490, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_d0b2e5d2394a4c089657679e89a19118(__active_22366_in_dense_22478, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22366_in_alt_22490)
                        __active_22366_in_dense_22478 = glam_release!(__active_22366_in_dense_22478, glam_args)
                        if __active_22366_in_alt_22490[]
                            __active_22366_in_alt_22490 = glam_release!(__active_22366_in_alt_22490, glam_args)
                            _active_22366 = glam_release!(_active_22366, glam_args)
                            _active_22366 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_22366_alt_22475, 0), finch_size(__active_22366_alt_22475, 1), ))
                            __active_22366_nnz_count_22446 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_22366_nnz_count_22446_local_28283 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22366_nnz_count_22446, ) = kernel_68d85ff95173488ebb66d3ae3eaa296e(__active_22366_alt_22475, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, _active_22366, __active_22366_nnz_count_22446, ___active_22366_nnz_count_22446_local_28283, finch_size(__active_22366_alt_22475, 0), finch_size(__active_22366_alt_22475, 1))
                            ___active_22366_nnz_count_22446_local_28283 = glam_release!(___active_22366_nnz_count_22446_local_28283, glam_args)
                            __active_22366_nnz_count_22446 = glam_release!(__active_22366_nnz_count_22446, glam_args)
                        else
                            __active_22366_in_alt_22490 = glam_release!(__active_22366_in_alt_22490, glam_args)
                        end
                        break
                    end
                    _changed_22355 = glam_release!(_changed_22355, glam_args)
                    __active_22368_size_22514 = glam_size(_active_22368, 0)
                    _hi_22340 = glam_release!(_hi_22340, glam_args)
                    _lo_22339 = glam_release!(_lo_22339, glam_args)
                    __active_22368_size_22515 = glam_size(_active_22368, 1)
                    ___active_22368_alt_22508_size_22516 = glam_size(__active_22368_alt_22508, 0)
                    ___active_22368_alt_22508_size_22517 = glam_size(__active_22368_alt_22508, 1)
                    __active_22368_est_22518 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __active_22368_use_dense_22513 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_089e88d4ce2f42469ee73df82cd56c5e(___active_22368_alt_22508_size_22516, ___active_22368_alt_22508_size_22517, __active_22368_size_22514, __active_22368_size_22515, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_est_22518, __active_22368_use_dense_22513)
                    ___active_22368_alt_22508_size_22516 = glam_release!(___active_22368_alt_22508_size_22516, glam_args)
                    ___active_22368_alt_22508_size_22517 = glam_release!(___active_22368_alt_22508_size_22517, glam_args)
                    __active_22368_est_22518 = glam_release!(__active_22368_est_22518, glam_args)
                    __active_22368_size_22514 = glam_release!(__active_22368_size_22514, glam_args)
                    __active_22368_size_22515 = glam_release!(__active_22368_size_22515, glam_args)
                    if __active_22368_use_dense_22513[]
                        _active_22368 = glam_release!(_active_22368, glam_args)
                        _active_22368 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_22319_prev_22367, 0), finch_size(__D_bucket_22319_prev_22367, 1), ))
                        __active_22368_nnz_count_22512 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_22368_nnz_count_22512_local_28410 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_nnz_count_22512, ) = kernel_5714a7de83f94d24931068f29d3c1d2e(__D_bucket_22319_prev_22367, _D_bucket_22319, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, D, _active_22368, __active_22368_nnz_count_22512, ___active_22368_nnz_count_22512_local_28410, finch_size(__D_bucket_22319_prev_22367, 0), finch_size(__D_bucket_22319_prev_22367, 1))
                        ___active_22368_nnz_count_22512_local_28410 = glam_release!(___active_22368_nnz_count_22512_local_28410, glam_args)
                        __active_22368_use_dense_22513 = glam_release!(__active_22368_use_dense_22513, glam_args)
                        __active_22368_stored_22519 = glam_nnz(_active_22368, __active_22368_nnz_count_22512, 0)
                        __active_22368_stored_22520 = glam_nnz(_active_22368, __active_22368_nnz_count_22512, 1)
                        __active_22368_nnz_count_22512 = glam_release!(__active_22368_nnz_count_22512, glam_args)
                        __active_22368_size_22521 = glam_size(_active_22368, 0)
                        __active_22368_size_22522 = glam_size(_active_22368, 1)
                        __active_22368_use_dense_22513 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_22368_to_sparse_22523 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_to_sparse_22523, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_aef878f696ab4772807f6f0b772c71df(__active_22368_stored_22519, __active_22368_stored_22520, __active_22368_size_22521, __active_22368_size_22522, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_use_dense_22513, __active_22368_to_sparse_22523)
                        __active_22368_size_22521 = glam_release!(__active_22368_size_22521, glam_args)
                        __active_22368_size_22522 = glam_release!(__active_22368_size_22522, glam_args)
                        __active_22368_stored_22519 = glam_release!(__active_22368_stored_22519, glam_args)
                        __active_22368_stored_22520 = glam_release!(__active_22368_stored_22520, glam_args)
                        if __active_22368_to_sparse_22523[]
                            __active_22368_to_sparse_22523 = glam_release!(__active_22368_to_sparse_22523, glam_args)
                            __active_22368_alt_22508 = glam_release!(__active_22368_alt_22508, glam_args)
                            __active_22368_alt_22508 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_22368, 0), finch_size(_active_22368, 1), ))
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_3f193ea7022e4fb0ba96d6f654bb4ae2(_active_22368, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_alt_22508, finch_size(_active_22368, 0), finch_size(_active_22368, 1))
                        else
                            __active_22368_to_sparse_22523 = glam_release!(__active_22368_to_sparse_22523, glam_args)
                        end
                    else
                        __active_22368_alt_22508 = glam_release!(__active_22368_alt_22508, glam_args)
                        __active_22368_alt_22508 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_22319_prev_22367, 0), finch_size(__D_bucket_22319_prev_22367, 1), ))
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_ca991f5a63b44c4f8045b224200bc1f4(__D_bucket_22319_prev_22367, _D_bucket_22319, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_use_dense_22513, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_alt_22508, finch_size(__D_bucket_22319_prev_22367, 0), finch_size(__D_bucket_22319_prev_22367, 1))
                    end
                    __active_22368_in_dense_22511 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, __active_22368_use_dense_22513, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_4a2fc97456f64eb8801fd1d71285a06c(__active_22368_use_dense_22513, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __active_22368_in_dense_22511)
                    if __active_22368_use_dense_22513[]
                        __active_22368_use_dense_22513 = glam_release!(__active_22368_use_dense_22513, glam_args)
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_28fe7acfc1ea40dd8125e020ac31458a(_active_22368, _D_bucket_22319, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, D, finch_size(_active_22368, 0), finch_size(_active_22368, 1))
                        __D_reached_heavy_22344_size_22497 = glam_size(_D_reached_heavy_22344, 0)
                        __D_reached_heavy_22344_size_22498 = glam_size(_D_reached_heavy_22344, 1)
                        ___D_reached_heavy_22344_alt_22491_size_22499 = glam_size(__D_reached_heavy_22344_alt_22491, 0)
                        ___D_reached_heavy_22344_alt_22491_size_22500 = glam_size(__D_reached_heavy_22344_alt_22491, 1)
                        __D_reached_heavy_22344_est_22501 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __D_reached_heavy_22344_use_dense_22496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_06e6fe378c80427c9a3057135894013d(___D_reached_heavy_22344_alt_22491_size_22499, ___D_reached_heavy_22344_alt_22491_size_22500, __D_reached_heavy_22344_size_22497, __D_reached_heavy_22344_size_22498, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_est_22501, __D_reached_heavy_22344_use_dense_22496)
                        ___D_reached_heavy_22344_alt_22491_size_22499 = glam_release!(___D_reached_heavy_22344_alt_22491_size_22499, glam_args)
                        ___D_reached_heavy_22344_alt_22491_size_22500 = glam_release!(___D_reached_heavy_22344_alt_22491_size_22500, glam_args)
                        __D_reached_heavy_22344_est_22501 = glam_release!(__D_reached_heavy_22344_est_22501, glam_args)
                        __D_reached_heavy_22344_size_22497 = glam_release!(__D_reached_heavy_22344_size_22497, glam_args)
                        __D_reached_heavy_22344_size_22498 = glam_release!(__D_reached_heavy_22344_size_22498, glam_args)
                        if __D_reached_heavy_22344_use_dense_22496[]
                            _D_reached_heavy_22344 = glam_release!(_D_reached_heavy_22344, glam_args)
                            _D_reached_heavy_22344 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22368, 0), finch_size(_G_H_22325, 1), ))
                            __D_reached_heavy_22344_nnz_count_22495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___D_reached_heavy_22344_nnz_count_22495_local_28960 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_nnz_count_22495, ) = kernel_9b13d508f2e34b0995d616d00eda3a85(_active_22368, _D_bucket_22319, _G_H_22325, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, D, _D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, ___D_reached_heavy_22344_nnz_count_22495_local_28960, finch_size(_active_22368, 0), finch_size(_active_22368, 1), finch_size(_G_H_22325, 1))
                            ___D_reached_heavy_22344_nnz_count_22495_local_28960 = glam_release!(___D_reached_heavy_22344_nnz_count_22495_local_28960, glam_args)
                            __D_reached_heavy_22344_use_dense_22496 = glam_release!(__D_reached_heavy_22344_use_dense_22496, glam_args)
                            __D_reached_heavy_22344_stored_22502 = glam_nnz(_D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, 0)
                            __D_reached_heavy_22344_stored_22503 = glam_nnz(_D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, 1)
                            __D_reached_heavy_22344_nnz_count_22495 = glam_release!(__D_reached_heavy_22344_nnz_count_22495, glam_args)
                            __D_reached_heavy_22344_size_22504 = glam_size(_D_reached_heavy_22344, 0)
                            __D_reached_heavy_22344_size_22505 = glam_size(_D_reached_heavy_22344, 1)
                            __D_reached_heavy_22344_use_dense_22496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __D_reached_heavy_22344_to_sparse_22506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_to_sparse_22506, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_c538bee737db461196c026314d81dc4a(__D_reached_heavy_22344_stored_22502, __D_reached_heavy_22344_stored_22503, __D_reached_heavy_22344_size_22504, __D_reached_heavy_22344_size_22505, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_use_dense_22496, __D_reached_heavy_22344_to_sparse_22506)
                            __D_reached_heavy_22344_size_22504 = glam_release!(__D_reached_heavy_22344_size_22504, glam_args)
                            __D_reached_heavy_22344_size_22505 = glam_release!(__D_reached_heavy_22344_size_22505, glam_args)
                            __D_reached_heavy_22344_stored_22502 = glam_release!(__D_reached_heavy_22344_stored_22502, glam_args)
                            __D_reached_heavy_22344_stored_22503 = glam_release!(__D_reached_heavy_22344_stored_22503, glam_args)
                            if __D_reached_heavy_22344_to_sparse_22506[]
                                __D_reached_heavy_22344_to_sparse_22506 = glam_release!(__D_reached_heavy_22344_to_sparse_22506, glam_args)
                                __D_reached_heavy_22344_alt_22491 = glam_release!(__D_reached_heavy_22344_alt_22491, glam_args)
                                __D_reached_heavy_22344_alt_22491 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_heavy_22344, 0), finch_size(_D_reached_heavy_22344, 1), ))
                                (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_db8bbfbec1f74a59887d415720e389f6(_D_reached_heavy_22344, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_alt_22491, finch_size(_D_reached_heavy_22344, 0), finch_size(_D_reached_heavy_22344, 1))
                            else
                                __D_reached_heavy_22344_to_sparse_22506 = glam_release!(__D_reached_heavy_22344_to_sparse_22506, glam_args)
                            end
                        else
                            __D_reached_heavy_22344_alt_22491 = glam_release!(__D_reached_heavy_22344_alt_22491, glam_args)
                            __D_reached_heavy_22344_alt_22491 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_22368, 0), finch_size(_G_H_22325, 1), ))
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_82094d5c022440698bec40caab8d773d(_active_22368, _D_bucket_22319, _G_H_22325, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_reached_heavy_22344, _G_L_22322, _active_22366, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_alt_22491, finch_size(_active_22368, 0), finch_size(_active_22368, 1), finch_size(_G_H_22325, 1))
                        end
                    else
                        __active_22368_use_dense_22513 = glam_release!(__active_22368_use_dense_22513, glam_args)
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_80051b24ed9d4f38bb78a96696f13ec2(__active_22368_alt_22508, _D_bucket_22319, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_in_dense_22511, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, finch_size(__active_22368_alt_22508, 0), finch_size(__active_22368_alt_22508, 1))
                        __D_reached_heavy_22344_size_22497 = glam_size(_D_reached_heavy_22344, 0)
                        __D_reached_heavy_22344_size_22498 = glam_size(_D_reached_heavy_22344, 1)
                        ___D_reached_heavy_22344_alt_22491_size_22499 = glam_size(__D_reached_heavy_22344_alt_22491, 0)
                        ___D_reached_heavy_22344_alt_22491_size_22500 = glam_size(__D_reached_heavy_22344_alt_22491, 1)
                        __D_reached_heavy_22344_est_22501 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __D_reached_heavy_22344_use_dense_22496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_06e6fe378c80427c9a3057135894013d(___D_reached_heavy_22344_alt_22491_size_22499, ___D_reached_heavy_22344_alt_22491_size_22500, __D_reached_heavy_22344_size_22497, __D_reached_heavy_22344_size_22498, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_est_22501, __D_reached_heavy_22344_use_dense_22496)
                        ___D_reached_heavy_22344_alt_22491_size_22499 = glam_release!(___D_reached_heavy_22344_alt_22491_size_22499, glam_args)
                        ___D_reached_heavy_22344_alt_22491_size_22500 = glam_release!(___D_reached_heavy_22344_alt_22491_size_22500, glam_args)
                        __D_reached_heavy_22344_est_22501 = glam_release!(__D_reached_heavy_22344_est_22501, glam_args)
                        __D_reached_heavy_22344_size_22497 = glam_release!(__D_reached_heavy_22344_size_22497, glam_args)
                        __D_reached_heavy_22344_size_22498 = glam_release!(__D_reached_heavy_22344_size_22498, glam_args)
                        if __D_reached_heavy_22344_use_dense_22496[]
                            _D_reached_heavy_22344 = glam_release!(_D_reached_heavy_22344, glam_args)
                            _D_reached_heavy_22344 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22368_alt_22508, 0), finch_size(_G_H_22325, 1), ))
                            __D_reached_heavy_22344_nnz_count_22495 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___D_reached_heavy_22344_nnz_count_22495_local_29283 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_nnz_count_22495, ) = kernel_1bb6ec249f5b413bb81751395f97011f(__active_22368_alt_22508, _D_bucket_22319, _G_H_22325, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_in_dense_22511, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, _D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, ___D_reached_heavy_22344_nnz_count_22495_local_29283, finch_size(__active_22368_alt_22508, 0), finch_size(__active_22368_alt_22508, 1), finch_size(_G_H_22325, 1))
                            ___D_reached_heavy_22344_nnz_count_22495_local_29283 = glam_release!(___D_reached_heavy_22344_nnz_count_22495_local_29283, glam_args)
                            __D_reached_heavy_22344_use_dense_22496 = glam_release!(__D_reached_heavy_22344_use_dense_22496, glam_args)
                            __D_reached_heavy_22344_stored_22502 = glam_nnz(_D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, 0)
                            __D_reached_heavy_22344_stored_22503 = glam_nnz(_D_reached_heavy_22344, __D_reached_heavy_22344_nnz_count_22495, 1)
                            __D_reached_heavy_22344_nnz_count_22495 = glam_release!(__D_reached_heavy_22344_nnz_count_22495, glam_args)
                            __D_reached_heavy_22344_size_22504 = glam_size(_D_reached_heavy_22344, 0)
                            __D_reached_heavy_22344_size_22505 = glam_size(_D_reached_heavy_22344, 1)
                            __D_reached_heavy_22344_use_dense_22496 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __D_reached_heavy_22344_to_sparse_22506 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_to_sparse_22506, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_c538bee737db461196c026314d81dc4a(__D_reached_heavy_22344_stored_22502, __D_reached_heavy_22344_stored_22503, __D_reached_heavy_22344_size_22504, __D_reached_heavy_22344_size_22505, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_use_dense_22496, __D_reached_heavy_22344_to_sparse_22506)
                            __D_reached_heavy_22344_size_22504 = glam_release!(__D_reached_heavy_22344_size_22504, glam_args)
                            __D_reached_heavy_22344_size_22505 = glam_release!(__D_reached_heavy_22344_size_22505, glam_args)
                            __D_reached_heavy_22344_stored_22502 = glam_release!(__D_reached_heavy_22344_stored_22502, glam_args)
                            __D_reached_heavy_22344_stored_22503 = glam_release!(__D_reached_heavy_22344_stored_22503, glam_args)
                            if __D_reached_heavy_22344_to_sparse_22506[]
                                __D_reached_heavy_22344_to_sparse_22506 = glam_release!(__D_reached_heavy_22344_to_sparse_22506, glam_args)
                                __D_reached_heavy_22344_alt_22491 = glam_release!(__D_reached_heavy_22344_alt_22491, glam_args)
                                __D_reached_heavy_22344_alt_22491 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_heavy_22344, 0), finch_size(_D_reached_heavy_22344, 1), ))
                                (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_db8bbfbec1f74a59887d415720e389f6(_D_reached_heavy_22344, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_alt_22491, finch_size(_D_reached_heavy_22344, 0), finch_size(_D_reached_heavy_22344, 1))
                            else
                                __D_reached_heavy_22344_to_sparse_22506 = glam_release!(__D_reached_heavy_22344_to_sparse_22506, glam_args)
                            end
                        else
                            __D_reached_heavy_22344_alt_22491 = glam_release!(__D_reached_heavy_22344_alt_22491, glam_args)
                            __D_reached_heavy_22344_alt_22491 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__active_22368_alt_22508, 0), finch_size(_G_H_22325, 1), ))
                            (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_552b2de97e144dd6a91beb6adc4a73f7(__active_22368_alt_22508, _D_bucket_22319, _G_H_22325, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_in_dense_22511, _D_reached_heavy_22344, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_alt_22491, finch_size(__active_22368_alt_22508, 0), finch_size(__active_22368_alt_22508, 1), finch_size(_G_H_22325, 1))
                        end
                    end
                    __D_reached_heavy_22344_in_dense_22494 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __D_reached_heavy_22344_use_dense_22496, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_4edc2e5b27a644429a3f144894ba8f57(__D_reached_heavy_22344_use_dense_22496, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, __D_reached_heavy_22344_in_dense_22494)
                    if __D_reached_heavy_22344_use_dense_22496[]
                        __D_reached_heavy_22344_use_dense_22496 = glam_release!(__D_reached_heavy_22344_use_dense_22496, glam_args)
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_e5e0b4ab441d4431b100c5b819932943(D, _D_reached_heavy_22344, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, finch_size(D, 0), finch_size(D, 1))
                    else
                        __D_reached_heavy_22344_use_dense_22496 = glam_release!(__D_reached_heavy_22344_use_dense_22496, glam_args)
                        (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, D, ) = kernel_bb6fe601d1b64b3dbb53076b19c13765(D, __D_reached_heavy_22344_alt_22491, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _delta_22317, _start_22318, finch_size(D, 0), finch_size(D, 1))
                    end
                    _remaining_22338 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_22347 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_22337_local_29659 = Finch.Scalar{0, Int64}(0)
                    __start_22318_local_29662 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_22317_local_29665 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_22338_local_29668 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _bucket_22337, _condition_22347, _delta_22317, _start_22318, D, ) = kernel_6e6652dad99140c0ba720be8665f2d3d(_bucket_22337, D, _start_22318, _delta_22317, __D_bucket_22319_prev_22367, __D_reached_22341_alt_22459, __D_reached_heavy_22344_alt_22491, __D_reached_heavy_22344_in_dense_22494, __active_22366_alt_22475, __active_22368_alt_22508, __active_22368_in_dense_22511, _D_bucket_22319, _D_reached_heavy_22344, _G_H_22325, _G_L_22322, _active_22366, _active_22368, _remaining_22338, _condition_22347, __bucket_22337_local_29659, __start_22318_local_29662, __delta_22317_local_29665, __remaining_22338_local_29668, finch_size(D, 0), finch_size(D, 1))
                    __bucket_22337_local_29659 = glam_release!(__bucket_22337_local_29659, glam_args)
                    __delta_22317_local_29665 = glam_release!(__delta_22317_local_29665, glam_args)
                    __remaining_22338_local_29668 = glam_release!(__remaining_22338_local_29668, glam_args)
                    __start_22318_local_29662 = glam_release!(__start_22318_local_29662, glam_args)
                    _remaining_22338 = glam_release!(_remaining_22338, glam_args)
                end
                _condition_22347 = glam_release!(_condition_22347, glam_args)
                __D_reached_heavy_22344_in_alt_22507 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_reached_heavy_22344_in_alt_22507, __active_22368_in_dense_22511, D, ) = kernel_182a0762ae694b27a0077066c62a7d3f(__D_reached_heavy_22344_in_dense_22494, __active_22368_in_dense_22511, D, __D_reached_heavy_22344_in_alt_22507)
                __D_bucket_22319_prev_22367 = glam_release!(__D_bucket_22319_prev_22367, glam_args)
                __D_reached_22341_alt_22459 = glam_release!(__D_reached_22341_alt_22459, glam_args)
                __D_reached_heavy_22344_alt_22491 = glam_release!(__D_reached_heavy_22344_alt_22491, glam_args)
                __D_reached_heavy_22344_in_dense_22494 = glam_release!(__D_reached_heavy_22344_in_dense_22494, glam_args)
                __active_22366_alt_22475 = glam_release!(__active_22366_alt_22475, glam_args)
                __active_22368_alt_22508 = glam_release!(__active_22368_alt_22508, glam_args)
                _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
                _D_reached_heavy_22344 = glam_release!(_D_reached_heavy_22344, glam_args)
                _G_H_22325 = glam_release!(_G_H_22325, glam_args)
                _G_L_22322 = glam_release!(_G_L_22322, glam_args)
                _active_22366 = glam_release!(_active_22366, glam_args)
                _active_22368 = glam_release!(_active_22368, glam_args)
                _bucket_22337 = glam_release!(_bucket_22337, glam_args)
                _delta_22317 = glam_release!(_delta_22317, glam_args)
                _start_22318 = glam_release!(_start_22318, glam_args)
                if __D_reached_heavy_22344_in_alt_22507[]
                    __D_reached_heavy_22344_in_alt_22507 = glam_release!(__D_reached_heavy_22344_in_alt_22507, glam_args)
                else
                    __D_reached_heavy_22344_in_alt_22507 = glam_release!(__D_reached_heavy_22344_in_alt_22507, glam_args)
                end
                __active_22368_in_alt_22524 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22368_in_alt_22524, D, ) = kernel_2fc0e3da9c3a4369b1c328be7f8da7ed(__active_22368_in_dense_22511, D, __active_22368_in_alt_22524)
                __active_22368_in_dense_22511 = glam_release!(__active_22368_in_dense_22511, glam_args)
                if __active_22368_in_alt_22524[]
                    __active_22368_in_alt_22524 = glam_release!(__active_22368_in_alt_22524, glam_args)
                else
                    __active_22368_in_alt_22524 = glam_release!(__active_22368_in_alt_22524, glam_args)
                end
                break
            end
            _condition_22347 = glam_release!(_condition_22347, glam_args)
            _D_bucket_22319 = glam_release!(_D_bucket_22319, glam_args)
            _D_reached_22341 = glam_release!(_D_reached_22341, glam_args)
            _G_H_22325 = glam_release!(_G_H_22325, glam_args)
            _G_L_22322 = glam_release!(_G_L_22322, glam_args)
            _bucket_22337 = glam_release!(_bucket_22337, glam_args)
            _delta_22317 = glam_release!(_delta_22317, glam_args)
            _start_22318 = glam_release!(_start_22318, glam_args)
        end
    else
        _condition_22350 = glam_release!(_condition_22350, glam_args)
        _init_arg_22361 = glam_size(D, 0)
        _init_arg_22362 = glam_size(D, 1)
        _changed_22359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_22359, _init_arg_22361, _init_arg_22362, D, G, ) = kernel_bc6bd21fdfc6472386f5a0731589e60a(_init_arg_22361, _init_arg_22362, D, G, _changed_22359)
        while _changed_22359[]
            _changed_22359 = glam_release!(_changed_22359, glam_args)
            _D_prev_22369 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_22369, _init_arg_22361, _init_arg_22362, D, G, ) = kernel_0075c3daf1bb4c43bfa8cc58ff1ea5d0(D, _init_arg_22361, _init_arg_22362, G, _D_prev_22369, finch_size(D, 0), finch_size(D, 1))
            _active_22370 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22361[]) * Int(_init_arg_22362[]))), Int(_init_arg_22362[])), Int(_init_arg_22361[])))
            _init_arg_22361 = glam_release!(_init_arg_22361, glam_args)
            _init_arg_22362 = glam_release!(_init_arg_22362, glam_args)
            __active_22370_nnz_count_22546 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_22370_nnz_count_22546 = glam_release!(__active_22370_nnz_count_22546, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_22359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            _D_new_nnz_count_22529 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            __changed_22359_local_29744 = Finch.Scalar{false, Bool}(false)
            __D_new_nnz_count_22529_local_29747 = Finch.Scalar{0, Int64}(0)
            (_D_prev_22369, _active_22370, _changed_22359, D, D_new, G, _D_new_nnz_count_22529, ) = kernel_3fc9bc47740c4c8bba10b6f60a34b1ba(D, G, _D_prev_22369, _active_22370, D_new, _changed_22359, _D_new_nnz_count_22529, __changed_22359_local_29744, __D_new_nnz_count_22529_local_29747, finch_size(D, 0), finch_size(D, 1))
            __D_new_nnz_count_22529_local_29747 = glam_release!(__D_new_nnz_count_22529_local_29747, glam_args)
            __changed_22359_local_29744 = glam_release!(__changed_22359_local_29744, glam_args)
            _D_new_nnz_count_22529 = glam_release!(_D_new_nnz_count_22529, glam_args)
            _init_arg_22526 = glam_size(D_new, 0)
            _init_arg_22527 = glam_size(D_new, 1)
            _D_new_alt_22525 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_22526[]) * Int(_init_arg_22527[]))), Int(_init_arg_22527[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22526[]) + 1)), zeros(Bool, Int(_init_arg_22526[]) * Int(_init_arg_22527[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22526[])))
            _init_arg_22526 = glam_release!(_init_arg_22526, glam_args)
            _init_arg_22527 = glam_release!(_init_arg_22527, glam_args)
            _D_new_in_dense_22528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, _changed_22359, D, D_new, G, ) = kernel_9b85cfd388934ff2a0f35b1415467508(_D_new_alt_22525, _D_prev_22369, _active_22370, _changed_22359, D, D_new, G, _D_new_in_dense_22528)
            _init_arg_22543 = glam_size(_active_22370, 0)
            _init_arg_22544 = glam_size(_active_22370, 1)
            __active_22370_alt_22542 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_22543[]) * Int(_init_arg_22544[]))), Int(_init_arg_22544[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_22543[]) + 1)), zeros(Bool, Int(_init_arg_22543[]) * Int(_init_arg_22544[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_22543[])))
            _init_arg_22543 = glam_release!(_init_arg_22543, glam_args)
            _init_arg_22544 = glam_release!(_init_arg_22544, glam_args)
            __active_22370_in_dense_22545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, _changed_22359, D, D_new, G, ) = kernel_6c0d9c10cbf0433097fa9afa8c312c9f(__active_22370_alt_22542, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, _changed_22359, D, D_new, G, __active_22370_in_dense_22545)
            while _changed_22359[]
                _changed_22359 = glam_release!(_changed_22359, glam_args)
                __active_22370_size_22548 = glam_size(_active_22370, 0)
                __active_22370_in_dense_22545 = glam_release!(__active_22370_in_dense_22545, glam_args)
                _D_new_in_dense_22528 = glam_release!(_D_new_in_dense_22528, glam_args)
                __active_22370_size_22549 = glam_size(_active_22370, 1)
                ___active_22370_alt_22542_size_22550 = glam_size(__active_22370_alt_22542, 0)
                ___active_22370_alt_22542_size_22551 = glam_size(__active_22370_alt_22542, 1)
                __active_22370_est_22552 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __active_22370_use_dense_22547 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22370_alt_22542, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_054ea3d428a54d24a450dcb2f2bad8e0(___active_22370_alt_22542_size_22550, ___active_22370_alt_22542_size_22551, __active_22370_size_22548, __active_22370_size_22549, __active_22370_alt_22542, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, __active_22370_est_22552, __active_22370_use_dense_22547)
                ___active_22370_alt_22542_size_22550 = glam_release!(___active_22370_alt_22542_size_22550, glam_args)
                ___active_22370_alt_22542_size_22551 = glam_release!(___active_22370_alt_22542_size_22551, glam_args)
                __active_22370_est_22552 = glam_release!(__active_22370_est_22552, glam_args)
                __active_22370_size_22548 = glam_release!(__active_22370_size_22548, glam_args)
                __active_22370_size_22549 = glam_release!(__active_22370_size_22549, glam_args)
                if __active_22370_use_dense_22547[]
                    _active_22370 = glam_release!(_active_22370, glam_args)
                    _active_22370 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_22369, 0), finch_size(_D_prev_22369, 1), ))
                    __active_22370_nnz_count_22546 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_22370_nnz_count_22546_local_29894 = Finch.Scalar{0, Int64}(0)
                    (__active_22370_alt_22542, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, __active_22370_nnz_count_22546, ) = kernel_46839231c82141119ab250856bb7a313(_D_prev_22369, D, __active_22370_alt_22542, _D_new_alt_22525, D_new, G, _active_22370, __active_22370_nnz_count_22546, ___active_22370_nnz_count_22546_local_29894, finch_size(_D_prev_22369, 0), finch_size(_D_prev_22369, 1))
                    ___active_22370_nnz_count_22546_local_29894 = glam_release!(___active_22370_nnz_count_22546_local_29894, glam_args)
                    __active_22370_use_dense_22547 = glam_release!(__active_22370_use_dense_22547, glam_args)
                    __active_22370_stored_22553 = glam_nnz(_active_22370, __active_22370_nnz_count_22546, 0)
                    __active_22370_stored_22554 = glam_nnz(_active_22370, __active_22370_nnz_count_22546, 1)
                    __active_22370_nnz_count_22546 = glam_release!(__active_22370_nnz_count_22546, glam_args)
                    __active_22370_size_22555 = glam_size(_active_22370, 0)
                    __active_22370_size_22556 = glam_size(_active_22370, 1)
                    __active_22370_use_dense_22547 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_22370_to_sparse_22557 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22370_alt_22542, __active_22370_to_sparse_22557, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_dae6056f515849e5b402047615d3e1d4(__active_22370_stored_22553, __active_22370_stored_22554, __active_22370_size_22555, __active_22370_size_22556, __active_22370_alt_22542, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, __active_22370_use_dense_22547, __active_22370_to_sparse_22557)
                    __active_22370_size_22555 = glam_release!(__active_22370_size_22555, glam_args)
                    __active_22370_size_22556 = glam_release!(__active_22370_size_22556, glam_args)
                    __active_22370_stored_22553 = glam_release!(__active_22370_stored_22553, glam_args)
                    __active_22370_stored_22554 = glam_release!(__active_22370_stored_22554, glam_args)
                    if __active_22370_to_sparse_22557[]
                        __active_22370_to_sparse_22557 = glam_release!(__active_22370_to_sparse_22557, glam_args)
                        __active_22370_alt_22542 = glam_release!(__active_22370_alt_22542, glam_args)
                        __active_22370_alt_22542 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_22370, 0), finch_size(_active_22370, 1), ))
                        (__active_22370_alt_22542, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_8603ced7b3624b48b3e1974c90eeb0dc(_active_22370, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, D, D_new, G, __active_22370_alt_22542, finch_size(_active_22370, 0), finch_size(_active_22370, 1))
                    else
                        __active_22370_to_sparse_22557 = glam_release!(__active_22370_to_sparse_22557, glam_args)
                    end
                else
                    __active_22370_alt_22542 = glam_release!(__active_22370_alt_22542, glam_args)
                    __active_22370_alt_22542 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_22369, 0), finch_size(_D_prev_22369, 1), ))
                    (__active_22370_alt_22542, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_dbd98afc066344c1981cd17a8f6db553(_D_prev_22369, D, __active_22370_use_dense_22547, _D_new_alt_22525, _active_22370, D_new, G, __active_22370_alt_22542, finch_size(_D_prev_22369, 0), finch_size(_D_prev_22369, 1))
                end
                __active_22370_in_dense_22545 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22370_alt_22542, __active_22370_in_dense_22545, __active_22370_use_dense_22547, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_d954c3707e1a4b07ac51c82b7164f256(__active_22370_use_dense_22547, __active_22370_alt_22542, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, __active_22370_in_dense_22545)
                if __active_22370_use_dense_22547[]
                    __active_22370_use_dense_22547 = glam_release!(__active_22370_use_dense_22547, glam_args)
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_467c012136514897abda85a4ac5527e4(_active_22370, D, _D_prev_22369, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, D_new, G, finch_size(_active_22370, 0), finch_size(_active_22370, 1))
                    _D_new_size_22531 = glam_size(D_new, 0)
                    _D_new_size_22532 = glam_size(D_new, 1)
                    __D_new_alt_22525_size_22533 = glam_size(_D_new_alt_22525, 0)
                    __D_new_alt_22525_size_22534 = glam_size(_D_new_alt_22525, 1)
                    _D_new_est_22535 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_new_use_dense_22530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(__D_new_alt_22525_size_22533, __D_new_alt_22525_size_22534, _D_new_size_22531, _D_new_size_22532, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_est_22535, _D_new_use_dense_22530)
                    __D_new_alt_22525_size_22533 = glam_release!(__D_new_alt_22525_size_22533, glam_args)
                    __D_new_alt_22525_size_22534 = glam_release!(__D_new_alt_22525_size_22534, glam_args)
                    _D_new_est_22535 = glam_release!(_D_new_est_22535, glam_args)
                    _D_new_size_22531 = glam_release!(_D_new_size_22531, glam_args)
                    _D_new_size_22532 = glam_release!(_D_new_size_22532, glam_args)
                    if _D_new_use_dense_22530[]
                        D_new = glam_release!(D_new, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_22370, 0), finch_size(G, 1), ))
                        _D_new_nnz_count_22529 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __D_new_nnz_count_22529_local_30210 = Finch.Scalar{0, Int64}(0)
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_nnz_count_22529, ) = kernel_15dd465e3a46496591652f8698c06e45(_active_22370, D, G, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, D_new, _D_new_nnz_count_22529, __D_new_nnz_count_22529_local_30210, finch_size(_active_22370, 0), finch_size(_active_22370, 1), finch_size(G, 1))
                        __D_new_nnz_count_22529_local_30210 = glam_release!(__D_new_nnz_count_22529_local_30210, glam_args)
                        _D_new_use_dense_22530 = glam_release!(_D_new_use_dense_22530, glam_args)
                        _D_new_stored_22536 = glam_nnz(D_new, _D_new_nnz_count_22529, 0)
                        _D_new_stored_22537 = glam_nnz(D_new, _D_new_nnz_count_22529, 1)
                        _D_new_nnz_count_22529 = glam_release!(_D_new_nnz_count_22529, glam_args)
                        _D_new_size_22538 = glam_size(D_new, 0)
                        _D_new_size_22539 = glam_size(D_new, 1)
                        _D_new_use_dense_22530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _D_new_to_sparse_22540 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_to_sparse_22540, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(_D_new_stored_22536, _D_new_stored_22537, _D_new_size_22538, _D_new_size_22539, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_use_dense_22530, _D_new_to_sparse_22540)
                        _D_new_size_22538 = glam_release!(_D_new_size_22538, glam_args)
                        _D_new_size_22539 = glam_release!(_D_new_size_22539, glam_args)
                        _D_new_stored_22536 = glam_release!(_D_new_stored_22536, glam_args)
                        _D_new_stored_22537 = glam_release!(_D_new_stored_22537, glam_args)
                        if _D_new_to_sparse_22540[]
                            _D_new_to_sparse_22540 = glam_release!(_D_new_to_sparse_22540, glam_args)
                            _D_new_alt_22525 = glam_release!(_D_new_alt_22525, glam_args)
                            _D_new_alt_22525 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                            (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_53c83be71512435ca115695deeea0689(D_new, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, G, _D_new_alt_22525, finch_size(D_new, 0), finch_size(D_new, 1))
                        else
                            _D_new_to_sparse_22540 = glam_release!(_D_new_to_sparse_22540, glam_args)
                        end
                    else
                        _D_new_alt_22525 = glam_release!(_D_new_alt_22525, glam_args)
                        _D_new_alt_22525 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_22370, 0), finch_size(G, 1), ))
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_68d6111685334d929132e89b27f696f9(_active_22370, D, G, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_use_dense_22530, _D_prev_22369, D_new, _D_new_alt_22525, finch_size(_active_22370, 0), finch_size(_active_22370, 1), finch_size(G, 1))
                    end
                else
                    __active_22370_use_dense_22547 = glam_release!(__active_22370_use_dense_22547, glam_args)
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_b6288e58f729419aa7ba8853da763d5a(__active_22370_alt_22542, D, _D_prev_22369, __active_22370_in_dense_22545, _D_new_alt_22525, _active_22370, D_new, G, finch_size(__active_22370_alt_22542, 0), finch_size(__active_22370_alt_22542, 1))
                    _D_new_size_22531 = glam_size(D_new, 0)
                    _D_new_size_22532 = glam_size(D_new, 1)
                    __D_new_alt_22525_size_22533 = glam_size(_D_new_alt_22525, 0)
                    __D_new_alt_22525_size_22534 = glam_size(_D_new_alt_22525, 1)
                    _D_new_est_22535 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _D_new_use_dense_22530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_d07ccea19a9f49bc99f2cf9c8c7d9fee(__D_new_alt_22525_size_22533, __D_new_alt_22525_size_22534, _D_new_size_22531, _D_new_size_22532, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_est_22535, _D_new_use_dense_22530)
                    __D_new_alt_22525_size_22533 = glam_release!(__D_new_alt_22525_size_22533, glam_args)
                    __D_new_alt_22525_size_22534 = glam_release!(__D_new_alt_22525_size_22534, glam_args)
                    _D_new_est_22535 = glam_release!(_D_new_est_22535, glam_args)
                    _D_new_size_22531 = glam_release!(_D_new_size_22531, glam_args)
                    _D_new_size_22532 = glam_release!(_D_new_size_22532, glam_args)
                    if _D_new_use_dense_22530[]
                        D_new = glam_release!(D_new, glam_args)
                        D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_22370_alt_22542, 0), finch_size(G, 1), ))
                        _D_new_nnz_count_22529 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __D_new_nnz_count_22529_local_30403 = Finch.Scalar{0, Int64}(0)
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_nnz_count_22529, ) = kernel_2efb2b17b354408f92fc52e1689aa0fe(__active_22370_alt_22542, D, G, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D_new, _D_new_nnz_count_22529, __D_new_nnz_count_22529_local_30403, finch_size(__active_22370_alt_22542, 0), finch_size(__active_22370_alt_22542, 1), finch_size(G, 1))
                        __D_new_nnz_count_22529_local_30403 = glam_release!(__D_new_nnz_count_22529_local_30403, glam_args)
                        _D_new_use_dense_22530 = glam_release!(_D_new_use_dense_22530, glam_args)
                        _D_new_stored_22536 = glam_nnz(D_new, _D_new_nnz_count_22529, 0)
                        _D_new_stored_22537 = glam_nnz(D_new, _D_new_nnz_count_22529, 1)
                        _D_new_nnz_count_22529 = glam_release!(_D_new_nnz_count_22529, glam_args)
                        _D_new_size_22538 = glam_size(D_new, 0)
                        _D_new_size_22539 = glam_size(D_new, 1)
                        _D_new_use_dense_22530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        _D_new_to_sparse_22540 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_to_sparse_22540, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_c1c1cbe9d2d84b9490131af8c8bf1dce(_D_new_stored_22536, _D_new_stored_22537, _D_new_size_22538, _D_new_size_22539, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_use_dense_22530, _D_new_to_sparse_22540)
                        _D_new_size_22538 = glam_release!(_D_new_size_22538, glam_args)
                        _D_new_size_22539 = glam_release!(_D_new_size_22539, glam_args)
                        _D_new_stored_22536 = glam_release!(_D_new_stored_22536, glam_args)
                        _D_new_stored_22537 = glam_release!(_D_new_stored_22537, glam_args)
                        if _D_new_to_sparse_22540[]
                            _D_new_to_sparse_22540 = glam_release!(_D_new_to_sparse_22540, glam_args)
                            _D_new_alt_22525 = glam_release!(_D_new_alt_22525, glam_args)
                            _D_new_alt_22525 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D_new, 0), finch_size(D_new, 1), ))
                            (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_53c83be71512435ca115695deeea0689(D_new, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, G, _D_new_alt_22525, finch_size(D_new, 0), finch_size(D_new, 1))
                        else
                            _D_new_to_sparse_22540 = glam_release!(_D_new_to_sparse_22540, glam_args)
                        end
                    else
                        _D_new_alt_22525 = glam_release!(_D_new_alt_22525, glam_args)
                        _D_new_alt_22525 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__active_22370_alt_22542, 0), finch_size(G, 1), ))
                        (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_e5f043efc4594678ae93d169edb94f61(__active_22370_alt_22542, D, G, __active_22370_in_dense_22545, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D_new, _D_new_alt_22525, finch_size(__active_22370_alt_22542, 0), finch_size(__active_22370_alt_22542, 1), finch_size(G, 1))
                    end
                end
                _D_new_in_dense_22528 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_new_use_dense_22530, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_eedec36e2cf54e228fcf9fb94a65b82e(_D_new_use_dense_22530, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_prev_22369, _active_22370, D, D_new, G, _D_new_in_dense_22528)
                if _D_new_use_dense_22530[]
                    _D_new_use_dense_22530 = glam_release!(_D_new_use_dense_22530, glam_args)
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_292e67a9206643d7bba38f3fb3576c74(D, D_new, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, G, finch_size(D, 0), finch_size(D, 1))
                else
                    _D_new_use_dense_22530 = glam_release!(_D_new_use_dense_22530, glam_args)
                    (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, D, D_new, G, ) = kernel_0ed127ff33e1462fbabfd4962d794f9a(D, _D_new_alt_22525, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_in_dense_22528, _D_prev_22369, _active_22370, D_new, G, finch_size(D, 0), finch_size(D, 1))
                end
                _changed_22359 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_22359_local_30621 = Finch.Scalar{false, Bool}(false)
                (__active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _D_prev_22369, _active_22370, _changed_22359, D, D_new, G, ) = kernel_39028659ea9f4aa98e4231f4a563d5c8(D, _D_prev_22369, __active_22370_alt_22542, __active_22370_in_dense_22545, _D_new_alt_22525, _D_new_in_dense_22528, _active_22370, D_new, G, _changed_22359, __changed_22359_local_30621, finch_size(D, 0), finch_size(D, 1))
                __changed_22359_local_30621 = glam_release!(__changed_22359_local_30621, glam_args)
            end
            _changed_22359 = glam_release!(_changed_22359, glam_args)
            _D_new_in_alt_22541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22370_in_dense_22545, _D_new_in_alt_22541, D, ) = kernel_1d17e6d3ef7442adbec5e08175f5458e(_D_new_in_dense_22528, __active_22370_in_dense_22545, D, _D_new_in_alt_22541)
            __active_22370_alt_22542 = glam_release!(__active_22370_alt_22542, glam_args)
            _D_new_alt_22525 = glam_release!(_D_new_alt_22525, glam_args)
            _D_new_in_dense_22528 = glam_release!(_D_new_in_dense_22528, glam_args)
            _D_prev_22369 = glam_release!(_D_prev_22369, glam_args)
            _active_22370 = glam_release!(_active_22370, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if _D_new_in_alt_22541[]
                _D_new_in_alt_22541 = glam_release!(_D_new_in_alt_22541, glam_args)
            else
                _D_new_in_alt_22541 = glam_release!(_D_new_in_alt_22541, glam_args)
            end
            __active_22370_in_alt_22558 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_22370_in_alt_22558, D, ) = kernel_2fc0e3da9c3a4369b1c328be7f8da7ed(__active_22370_in_dense_22545, D, __active_22370_in_alt_22558)
            __active_22370_in_dense_22545 = glam_release!(__active_22370_in_dense_22545, glam_args)
            if __active_22370_in_alt_22558[]
                __active_22370_in_alt_22558 = glam_release!(__active_22370_in_alt_22558, glam_args)
            else
                __active_22370_in_alt_22558 = glam_release!(__active_22370_in_alt_22558, glam_args)
            end
            break
        end
        _changed_22359 = glam_release!(_changed_22359, glam_args)
        _init_arg_22361 = glam_release!(_init_arg_22361, glam_args)
        _init_arg_22362 = glam_release!(_init_arg_22362, glam_args)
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
