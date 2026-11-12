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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#20311 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20312 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#20311_local#20518 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#20312, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_05adbcf9a3b1452ba86221677b1fd26b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v3 .= Inf
        for v15 = 1:v7
            for v16 = 1:v8
                v3[v16,v15] <<Finch.initwrite(Inf)>>= ifelse(v0[v16,v15],0.0,Inf)
            end
        end
        v6 .= true
        for v17 = 1:v9
            for v18 = 1:v10
                v6[] &= (0 <= v1[v18,v17])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v6[]
        return v5,v3,v2,v1
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#20280_local#20535 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#20279, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_dbd6cdb71d684df1ae765c1ba3b119d0(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#20281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#20282 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20283 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#20290 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#20310 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#20279_local#20593 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#20290_local#20596 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#20281, #condition#20310, #delta#20279, #init_arg#20282, #init_arg#20283, #start#20280, D, G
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
    Finch.@finch_kernel function kernel_933b159ffdc842ac92c0002987573e22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #D_bucket#20281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20295 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20292 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20298 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20281, #D_reached#20295, #bucket#20291, #condition#20298, #delta#20279, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a5e5ac563c1f46e3b3b4c03e13ecc3e0(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#20322 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_in_dense#20348 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_nnz_count#20349 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20293_local#20714 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#20717 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20314_nnz_count#20349_local#20720 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_in_dense#20348, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #changed#20322, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G, ##active#20314_nnz_count#20349
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_d44f4f8ef07a4bc8b81d44fbdb10cf7f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v10[]
        v19 .= 0.0
        v19[] := v11[]
        v18[] := (v0[] + (v1[] * v2[]))
        v19[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v20 .= 0
        v13 .= Inf
        for v35 = 1:v21
            for v36 = 1:v22
                let v37 = v3[v36,v35]
                    v12[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf)
                    v20[] += !isequal(ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf),Inf)
                    v13[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v18[]),(v37 < v19[])),v37,Inf)
                end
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
# arguments: ##active#20314_stored#20370 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_stored#20371 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20372 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_size#20368 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_size#20369 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_est#20374 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_use_dense#20367 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20367, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5327e9e8123409aa700008b843c8d89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 6
# arguments: #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_nnz_count#20366 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20295_new#20321_nnz_count#20366_local#20864 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G, ###D_reached#20295_new#20321_nnz_count#20366
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_7342f29c071f4fe3a402d7a9d402bb9d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        for v33 = 1:v19
                            v13[v33,v30] <<min>>= (v32 + v1[v33,v31])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v34 = 1:v16
            for v35 = 1:v19
                v15[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 7
# arguments: ###D_reached#20295_new#20321_stored#20375 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_stored#20376 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_size#20377 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_size#20378 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20367 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_to_sparse#20379 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_to_sparse#20379, ###D_reached#20295_new#20321_use_dense#20367, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cbf6420c1f5c4f11b2dfc417a8157e01(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 8
# arguments: ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20367 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20367, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_454585de662e45668f16afc9408e93e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        v14[v30,v29] <<Finch.initwrite(Inf)>>= v31
                    end
                end
            end
        end
        return v14,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 9
# arguments: #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20367 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20367, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_ea7b6de153fe4d97bc6edef81a9c56db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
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
# arguments: ###D_reached#20295_new#20321_use_dense#20367 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0bcf5f0a58b14179b9f9d50caa14d159(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 11
# arguments: ###active#20314_alt#20345_size#20383 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20314_alt#20345_stored#20384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20385 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_size#20381 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_size#20382 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_est#20387 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_use_dense#20380 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20380, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cf31e13b239746debb6757348cacdde2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v20[] := (v19[] > (0.04 * (v4[] * v5[])))
        return v6,v20,v7,v8,v9,v10,v3,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 12
# arguments: ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_nnz_count#20366 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20295_new#20321_nnz_count#20366_local#21165 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G, ###D_reached#20295_new#20321_nnz_count#20366
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_6a80f102a11f4a93bde8057a32c6eefb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        for v33 = 1:v19
                            v13[v33,v30] <<min>>= (v32 + v1[v33,v31])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v34 = 1:v16
            for v35 = 1:v19
                v15[] += !isequal(v13[v35,v34],Inf)
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

# block kernel 13
# arguments: ###D_reached#20295_new#20321_stored#20388 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_stored#20389 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_size#20390 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_size#20391 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20380 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_to_sparse#20392 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_to_sparse#20392, ###D_reached#20295_new#20321_use_dense#20380, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_cbf6420c1f5c4f11b2dfc417a8157e01

# block kernel 14
# arguments: ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20380 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20380, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_454585de662e45668f16afc9408e93e0

# block kernel 15
# arguments: ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_use_dense#20380 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_use_dense#20380, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_3c5c45d2cd9146a885847df102cb761e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            let v33 = v1[v32,v30]
                                if !isequal((v31 + v33),Inf)
                                    v14[v32,v29] <<min>>= (v31 + v33)
                                end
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
# arguments: ###D_reached#20295_new#20321_use_dense#20380 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_0bcf5f0a58b14179b9f9d50caa14d159

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f61c82c2c4584909841ecb5f5602949f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 18
# arguments: ###D_reached#20295_new#20321_stored#20353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_stored#20354 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_size#20351 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20314_size#20352 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_est#20355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0345e61c634148a4b176d487b6df772c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := min((v0[] * v1[]),(v2[] * v3[]))
        v20[] := (v19[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v20,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 19
# arguments: ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_nnz_count#20349 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20293_local#21605 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#21608 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20314_nnz_count#20349_local#21611 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G, ##active#20314_nnz_count#20349
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_792aacc4d7e24bcaa6dd76c60d4c73e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v33 = 1:v19
            for v34 = 1:v20
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf)
                            v18[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf),Inf)
                        end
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
# arguments: ##active#20314_stored#20356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_stored#20357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_size#20358 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20314_size#20359 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_to_sparse#20360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_to_sparse#20360, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9f7f4c8fe8734eeea533400a2a666478(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v6,v7,v8,v20,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 21
# arguments: #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_10993a7562c24b458687093e8ecdfbf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v15[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    end
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 22
# arguments: ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#20293_local#21662 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#21665 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_5ca5d8d9e1cf474e9a6db59f77408ff5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v2[v33,v32]
                    let v35 = v1[v33,v32]
                        let v36 = v0[v33,v32]
                            if !isequal(ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf),Inf)
                                v15[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_eed068a843af4a55bb265f2c4590f0d9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 24
# arguments: ###D_reached#20295_new#20321_stored#20353 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_stored#20354 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_size#20351 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20314_size#20352 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_est#20355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_0345e61c634148a4b176d487b6df772c

# block kernel 25
# arguments: ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_nnz_count#20349 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20293_local#21876 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#21879 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20314_nnz_count#20349_local#21882 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G, ##active#20314_nnz_count#20349
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_7c52f64e62484a76b86da2abe25a97cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v14 .= Inf
        v18 .= 0
        for v33 = 1:v19
            for v34 = 1:v20
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v14[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf)
                            v18[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf))),ifelse(Finch.and((v35 >= v16[]),(v35 < v17[])),v35,Inf),Inf),Inf)
                        end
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
# arguments: ##active#20314_stored#20356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_stored#20357 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20314_size#20358 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20314_size#20359 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20314_to_sparse#20360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_to_sparse#20360, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_9f7f4c8fe8734eeea533400a2a666478

# block kernel 27
# arguments: #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
# reuses kernel_10993a7562c24b458687093e8ecdfbf8

# block kernel 28
# arguments: ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#20293_local#21933 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#21936 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_1a634af590a74a9fa77a5631859c43b4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v3[]
        v17 .= 0.0
        v17[] := v4[]
        v15 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v2[v33,v32]
                    let v35 = v1[v33,v32]
                        let v36 = v0[v33,v32]
                            if !isequal(ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf),Inf)
                                v15[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v36,Inf),!isequal(v35,ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf))),ifelse(Finch.and((v34 >= v16[]),(v34 < v17[])),v34,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

# block kernel 29
# arguments: ##active#20314_use_dense#20350 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_in_dense#20348 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_in_dense#20348, ##active#20314_use_dense#20350, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_93b4f79459ba4fb8baa4bf3a6b8740a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 30
# arguments: #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_in_dense#20348 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20322 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#20293_local#22095 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#22098 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#20322_local#22101 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_in_dense#20348, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #changed#20322, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v21 = 1
    Finch.@finch_kernel function kernel_f6f9af506c8c40e5a3b8f2b4f34928fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v34 = 1:v20
            for v35 = 1:v21
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v17[]),(v36 < v18[])),v36,Inf)
                        end
                        v19[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 31
# arguments: ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20293 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20294 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20281_prev#20313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_in_dense#20348 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20322 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#20293_local#22156 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20294_local#22159 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#20322_local#22162 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_bucket#20281_prev#20313, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_in_dense#20348, #G_stored#20373, #G_stored#20386, #active#20314, #bucket#20291, #changed#20322, #delta#20279, #hi#20294, #lo#20293, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_b9036e14939a4dea9c659334e9708754(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v2[]
        v18 .= 0.0
        v18[] := v3[]
        v19 .= false
        for v34 = 1:v20
            for v35 = 1:v21
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v17[]),(v36 < v18[])),v36,Inf)
                        end
                        v19[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        v16 .= false
        v16[] := v19[]
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

# block kernel 32
# arguments: ##active#20314_in_dense#20348 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_in_alt#20361 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_dense#20365, ##D_reached#20295_new#20321, ##active#20314_alt#20345, ##active#20314_in_alt#20361, #G_stored#20373, #G_stored#20386, #bucket#20291, #delta#20279, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_36ab4029b12c47c297a57d6ef7a44139(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 33
# arguments: ###D_reached#20295_new#20321_in_dense#20365 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_in_alt#20393 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20295_new#20321_alt#20362, ###D_reached#20295_new#20321_in_alt#20393, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #bucket#20291, #delta#20279, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_64f0476a4d854a4c975b716c278a235a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 34
# arguments: ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20295_new#20321_nnz_count#20366 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20295_new#20321_nnz_count#20366_local#22233 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #bucket#20291, #delta#20279, #start#20280, D, G, ###D_reached#20295_new#20321_nnz_count#20366
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_8bd2bd6e399e4164aa96d63cd36d29a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= Inf
        v11 .= 0
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v0[v23,v22]
                    v9[v23,v22] <<Finch.initwrite(Inf)>>= v24
                    v11[] += !isequal(v24,Inf)
                end
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 35
# arguments: #bucket#20291 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20295_new#20321_alt#20362 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20295_new#20321 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20314_alt#20345 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20373 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20386 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#20292 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20298 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#20291_local#22272 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#20280_local#22275 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#20279_local#22278 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#20292_local#22281 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20295_new#20321_alt#20362, ##D_reached#20295_new#20321, ##active#20314_alt#20345, #G_stored#20373, #G_stored#20386, #bucket#20291, #condition#20298, #delta#20279, #start#20280, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v17 = 1
    Finch.@finch_kernel function kernel_b28e308c08e8469e9cb863ccec89ce2e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v12 .= 0
        v12[] := v0[]
        v13 .= Inf
        v13[] := v2[]
        v14 .= 0.0
        v14[] := v3[]
        v12[] += 1
        v15 .= 0
        for v26 = 1:v16
            for v27 = 1:v17
                let v28 = v1[v27,v26]
                    v15[] += Finch.and((v28 >= (v13[] + (v12[] * v14[]))),!isequal(v28,Inf))
                end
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
# arguments: #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#20282 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#20283 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#20279_local#20631 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#20281, #G_H#20287, #G_L#20284, #delta#20279, #init_arg#20282, #init_arg#20283, #start#20280, D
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
    Finch.@finch_kernel function kernel_212be8d9cc774c22ba9cc4c446e98a49(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

# block kernel 37
# arguments: #D_bucket#20281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#20303 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#20300 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20309 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#20281, #D_reached#20303, #G_H#20287, #G_L#20284, #bucket#20299, #condition#20309, #delta#20279, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7b6f4b87083543d98c5c2883af8d3741(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

# block kernel 38
# arguments: #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#20330 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20316_in_dense#20397 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20316_nnz_count#20398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20301_local#22372 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#22375 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20316_nnz_count#20398_local#22378 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_in_dense#20397, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #changed#20330, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ##active#20316_nnz_count#20398
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_de8484acdedd4a6cae9e6745a13a52a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v19[] := v11[]
        v20 .= 0.0
        v20[] := v12[]
        v19[] := (v0[] + (v1[] * v2[]))
        v20[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v21 .= 0
        v14 .= Inf
        for v38 = 1:v22
            for v39 = 1:v23
                let v40 = v3[v39,v38]
                    v13[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v40 >= v19[]),(v40 < v20[])),v40,Inf)
                    v21[] += !isequal(ifelse(Finch.and((v40 >= v19[]),(v40 < v20[])),v40,Inf),Inf)
                    v14[v39,v38] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v40 >= v19[]),(v40 < v20[])),v40,Inf)
                end
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        v11 .= 0.0
        v11[] := v19[]
        v12 .= 0.0
        v12[] := v20[]
        v18 .= 0
        v18[] := v21[]
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

# block kernel 39
# arguments: ##active#20316_stored#20419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_stored#20420 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_size#20421 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_size#20417 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_size#20418 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_est#20423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_use_dense#20416 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20416, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0dd9750de59644108a3bc65f787ade9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 40
# arguments: #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_nnz_count#20415 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20303_new#20329_nnz_count#20415_local#22538 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ###D_reached#20303_new#20329_nnz_count#20415
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v20 = 1
    Finch.@finch_kernel function kernel_e1a8102de25f410e8da82b31dfd865de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v14 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        for v36 = 1:v20
                            v14[v36,v33] <<min>>= (v35 + v1[v36,v34])
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v20
                v16[] += !isequal(v14[v38,v37],Inf)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 41
# arguments: ###D_reached#20303_new#20329_stored#20424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_stored#20425 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_size#20426 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_size#20427 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20416 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_to_sparse#20428 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_to_sparse#20428, ###D_reached#20303_new#20329_use_dense#20416, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79bdd405808e4613ba4f2c33791ed5d2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v20,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 42
# arguments: ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20416 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20416, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_3ccf05150ed748e0a8c32917b14d2d8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        v15[v33,v32] <<Finch.initwrite(Inf)>>= v34
                    end
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 43
# arguments: #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20416 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20416, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_2f2ab7b384f1424291cdfdb01c6da59f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 44
# arguments: ###D_reached#20303_new#20329_use_dense#20416 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_51557f36c8544e24b7b967160c657291(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 45
# arguments: ###active#20316_alt#20394_size#20432 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20316_alt#20394_stored#20433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_size#20434 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_size#20430 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_size#20431 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_est#20436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_use_dense#20429 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20429, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_86e14f37fb234195b51f91312149f3a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min(((max(v0[],1) * max(min(v1[],v2[]),1)) * max(v3[],1)),(v4[] * v5[]))
        v21[] := (v20[] > (0.04 * (v4[] * v5[])))
        return v6,v21,v7,v8,v9,v3,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 46
# arguments: ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_nnz_count#20415 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20303_new#20329_nnz_count#20415_local#22863 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ###D_reached#20303_new#20329_nnz_count#20415
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v20 = 1
    Finch.@finch_kernel function kernel_536685a6d79f46bb9f50140935d57af8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v20)
        v14 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        for v36 = 1:v20
                            v14[v36,v33] <<min>>= (v35 + v1[v36,v34])
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v37 = 1:v17
            for v38 = 1:v20
                v16[] += !isequal(v14[v38,v37],Inf)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 47
# arguments: ###D_reached#20303_new#20329_stored#20437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_stored#20438 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_size#20439 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_size#20440 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_to_sparse#20441 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_to_sparse#20441, ###D_reached#20303_new#20329_use_dense#20429, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_79bdd405808e4613ba4f2c33791ed5d2

# block kernel 48
# arguments: ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20429, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_3ccf05150ed748e0a8c32917b14d2d8e

# block kernel 49
# arguments: ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_use_dense#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_use_dense#20429, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v19 = 1
    Finch.@finch_kernel function kernel_cb9158a2f2ba4551a4dd32fc2a4fb91f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v15 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v15[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 50
# arguments: ###D_reached#20303_new#20329_use_dense#20429 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_51557f36c8544e24b7b967160c657291

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ab856e963ec84778a357489fcaad3c52(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 52
# arguments: ###D_reached#20303_new#20329_stored#20402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_stored#20403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_size#20400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20316_size#20401 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_est#20404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6fe0000700fb42e3b34cb4abd16c7ec9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v7,v8,v9,v10,v21,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 53
# arguments: ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_nnz_count#20398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20301_local#23339 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23342 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20316_nnz_count#20398_local#23345 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ##active#20316_nnz_count#20398
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_84d022ca98844a47a30fcc5bf1a517ea(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v15 .= Inf
        v19 .= 0
        for v36 = 1:v20
            for v37 = 1:v21
                let v38 = v2[v37,v36]
                    let v39 = v1[v37,v36]
                        let v40 = v0[v37,v36]
                            v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v40,Inf),!isequal(v39,ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf))),ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf),Inf)
                            v19[] += !isequal(ifelse(Finch.and(!isequal(v40,Inf),!isequal(v39,ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf))),ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v16 .= 0
        v16[] := v19[]
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

# block kernel 54
# arguments: ##active#20316_stored#20405 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_stored#20406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_size#20407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20316_size#20408 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20316_to_sparse#20409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_to_sparse#20409, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c6c3cf331654a08b4d6ce88aafbc753(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v7,v8,v9,v10,v21,v20,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 55
# arguments: #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_eca24096d4f347e8aef290be3e681a61(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        v16[v34,v33] <<Finch.initwrite(Inf)>>= v35
                    end
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 56
# arguments: ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#20301_local#23400 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23403 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_dcc379dbd31547f1830ea1f5ddd471a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v16 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v2[v36,v35]
                    let v38 = v1[v36,v35]
                        let v39 = v0[v36,v35]
                            if !isequal(ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf))),ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf),Inf),Inf)
                                v16[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf))),ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_b7eb3b09ee554edd8c4841e7ccd913a1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

# block kernel 58
# arguments: ###D_reached#20303_new#20329_stored#20402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_stored#20403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_size#20400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20316_size#20401 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_est#20404 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_6fe0000700fb42e3b34cb4abd16c7ec9

# block kernel 59
# arguments: ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_nnz_count#20398 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#20301_local#23630 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23633 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ###active#20316_nnz_count#20398_local#23636 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ##active#20316_nnz_count#20398
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_08feeacff6404e32b75566d6793ec48b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v15 .= Inf
        v19 .= 0
        for v36 = 1:v20
            for v37 = 1:v21
                let v38 = v2[v37,v36]
                    let v39 = v1[v37,v36]
                        let v40 = v0[v37,v36]
                            v15[v37,v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v40,Inf),!isequal(v39,ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf))),ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf),Inf)
                            v19[] += !isequal(ifelse(Finch.and(!isequal(v40,Inf),!isequal(v39,ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf))),ifelse(Finch.and((v38 >= v17[]),(v38 < v18[])),v38,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        v16 .= 0
        v16[] := v19[]
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

# block kernel 60
# arguments: ##active#20316_stored#20405 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_stored#20406 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_size#20407 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20316_size#20408 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20316_to_sparse#20409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_to_sparse#20409, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_3c6c3cf331654a08b4d6ce88aafbc753

# block kernel 61
# arguments: #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
# reuses kernel_eca24096d4f347e8aef290be3e681a61

# block kernel 62
# arguments: ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##lo#20301_local#23691 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23694 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_c04e2b86617a479592e98adb13f37926(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v17 .= 0.0
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        v16 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v2[v36,v35]
                    let v38 = v1[v36,v35]
                        let v39 = v0[v36,v35]
                            if !isequal(ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf))),ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf),Inf),Inf)
                                v16[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v39,Inf),!isequal(v38,ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf))),ifelse(Finch.and((v37 >= v17[]),(v37 < v18[])),v37,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

# block kernel 63
# arguments: ##active#20316_use_dense#20399 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_in_dense#20397 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_in_dense#20397, ##active#20316_use_dense#20399, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_02a62bd6d5a74598aae545e3c18af6d4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 64
# arguments: #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_in_dense#20397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#20330 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#20301_local#23865 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23868 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#20330_local#23871 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_in_dense#20397, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #changed#20330, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_c197b96cab4f4320b0880d1356acceda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0.0
        v19[] := v3[]
        v20 .= false
        for v37 = 1:v21
            for v38 = 1:v22
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        if !isequal(v40,Inf)
                            v4[v38,v37] := ifelse(Finch.and((v39 >= v18[]),(v39 < v19[])),v39,Inf)
                        end
                        v20[] |= !isequal(v40,Inf)
                    end
                end
            end
        end
        v17 .= false
        v17[] := v20[]
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

# block kernel 65
# arguments: ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#20281_prev#20315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_in_dense#20397 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#20330 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#20301_local#23930 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#23933 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#20330_local#23936 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_bucket#20281_prev#20315, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_in_dense#20397, #G_H#20287, #G_L#20284, #active#20316, #bucket#20299, #changed#20330, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{false, Bool}(false)
        v21 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_679d39d37497411f9133fd9ab7514ca9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0.0
        v19[] := v3[]
        v20 .= false
        for v37 = 1:v21
            for v38 = 1:v22
                let v39 = v1[v38,v37]
                    let v40 = v0[v38,v37]
                        if !isequal(v40,Inf)
                            v4[v38,v37] := ifelse(Finch.and((v39 >= v18[]),(v39 < v19[])),v39,Inf)
                        end
                        v20[] |= !isequal(v40,Inf)
                    end
                end
            end
        end
        v17 .= false
        v17[] := v20[]
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

# block kernel 66
# arguments: ##active#20316_in_dense#20397 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20316_in_alt#20410 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_dense#20414, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, ##active#20316_in_alt#20410, #G_H#20287, #G_L#20284, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_48418a4af6ea40afbc502854567ab10e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 67
# arguments: ###D_reached#20303_new#20329_in_dense#20414 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_in_alt#20442 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#20303_new#20329_alt#20411, ###D_reached#20303_new#20329_in_alt#20442, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_84fcf2a80469405595f6bb6b05ca72a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 68
# arguments: ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#20303_new#20329_nnz_count#20415 :: FiberTensorFType(ElementLevelFType(fv=0)), ####D_reached#20303_new#20329_nnz_count#20415_local#24023 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #bucket#20299, #delta#20279, #hi#20302, #lo#20301, #start#20280, D, ###D_reached#20303_new#20329_nnz_count#20415
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_e929c3fd07c242d89a0eb0d32ec34c2a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        v14 .= 0
        for v27 = 1:v15
            for v28 = 1:v16
                let v29 = v0[v28,v27]
                    v12[v28,v27] <<Finch.initwrite(Inf)>>= v29
                    v14[] += !isequal(v29,Inf)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#20301 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#20302 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#20287 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#20299 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#20280 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#20279 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#20303_new#20329_alt#20411 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#20303_new#20329 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#20284_stored#20422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#20284_stored#20435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20316_alt#20394 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#20284 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#20281 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#20306 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#20300 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#20309 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#20301_local#24085 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#20302_local#24088 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##bucket#20299_local#24091 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#20280_local#24094 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#20279_local#24097 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#20300_local#24100 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ###D_reached#20303_new#20329_alt#20411, ##D_reached#20303_new#20329, ##G_L#20284_stored#20422, ##G_L#20284_stored#20435, ##active#20316_alt#20394, #G_H#20287, #G_L#20284, #bucket#20299, #condition#20309, #delta#20279, #start#20280, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{Inf, Float64}(Inf)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v24 = 1
    Finch.@finch_kernel function kernel_7056748bc59c4664bd9c19f1ff1304bb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v19 .= 0
        v19[] := v4[]
        v20 .= Inf
        v20[] := v5[]
        v21 .= 0.0
        v21[] := v6[]
        v13 .= Inf
        for v39 = 1:v23
            for v40 = 1:v24
                let v41 = v0[v40,v39]
                    v13[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v41 >= v17[]),(v41 < v18[])),v41,Inf)
                end
            end
        end
        v14 .= Inf
        for v42 = 1:v23
            for v43 = 1:v24
                let v44 = v13[v43,v42]
                    if !isequal(v44,Inf)
                        for v45 = 1:v24
                            let v46 = v3[v45,v43]
                                if !isequal((v44 + v46),Inf)
                                    v14[v45,v42] <<min>>= (v44 + v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v47 = 1:v23
            for v48 = 1:v24
                v0[v48,v47] <<min>>= v14[v48,v47]
            end
        end
        v19[] += 1
        v22 .= 0
        for v49 = 1:v23
            for v50 = 1:v24
                let v51 = v0[v50,v49]
                    v22[] += Finch.and((v51 >= (v20[] + (v19[] * v21[]))),!isequal(v51,Inf))
                end
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v22[] > 0)
        v4 .= 0
        v4[] := v19[]
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

# block kernel 70
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_nnz_count#20447 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20320_nnz_count#20447_local#20564 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#20319, #active#20320, D, D_new, G, ##active#20320_nnz_count#20447
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_7f86251b5bad495883accce6a9a3577d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v3 .= Inf
        v6 .= 0
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    v3[v18,v17] <<Finch.initwrite(Inf)>>= v19
                    v6[] += !isequal(v19,Inf)
                    v4[v18,v17] <<Finch.initwrite(Inf)>>= v19
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v4,v3,v0,v1,v2,v5
    end
end)

# block kernel 71
# arguments: #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20338 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#20337, #D_prev#20319, #active#20320, #changed#20338, D, G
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

# block kernel 72
# arguments: ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#20338 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#20320_alt#20443, ##active#20320_in_dense#20446, #D_new_new#20337, #D_prev#20319, #active#20320, #changed#20338, D, G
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

# block kernel 73
# arguments: ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#20338 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_in_dense#20446, #D_new_new#20337, #D_prev#20319, #active#20320, #changed#20338, D, G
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

# block kernel 74
# arguments: ##active#20320_stored#20470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_stored#20471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20472 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_size#20468 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_size#20469 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_est#20474 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_use_dense#20467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20467, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 75
# arguments: #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_nnz_count#20466 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#20337_nnz_count#20466_local#24282 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#20337_alt#20462, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G, ##D_new_new#20337_nnz_count#20466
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

# block kernel 76
# arguments: ##D_new_new#20337_stored#20475 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20476 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_size#20477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_size#20478 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_to_sparse#20479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_to_sparse#20479, ##D_new_new#20337_use_dense#20467, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 77
# arguments: #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20467, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 78
# arguments: #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20467, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 79
# arguments: ##D_new_new#20337_use_dense#20467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 80
# arguments: ###active#20320_alt#20443_size#20483 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20320_alt#20443_stored#20484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#20485 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_size#20481 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_size#20482 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_est#20487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_use_dense#20480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20480, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 81
# arguments: ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_nnz_count#20466 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_new_new#20337_nnz_count#20466_local#24523 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#20337_alt#20462, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G, ##D_new_new#20337_nnz_count#20466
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

# block kernel 82
# arguments: ##D_new_new#20337_stored#20488 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20489 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_size#20490 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_size#20491 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20480 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_to_sparse#20492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_to_sparse#20492, ##D_new_new#20337_use_dense#20480, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_90b894011e714d4582ee93a56fb71e0b

# block kernel 83
# arguments: #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20480 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20480, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_70746842032a444dbb2651aded87f2aa

# block kernel 84
# arguments: ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_use_dense#20480 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_use_dense#20480, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 85
# arguments: ##D_new_new#20337_use_dense#20480 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_373f88eade454b29930bd3c02f835c33

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 87
# arguments: #D_stored#20451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#20452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_size#20449 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20320_size#20450 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_est#20455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 88
# arguments: #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_nnz_count#20447 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20320_nnz_count#20447_local#24877 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G, ##active#20320_nnz_count#20447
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

# block kernel 89
# arguments: ##active#20320_stored#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_stored#20457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_size#20458 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20320_size#20459 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_to_sparse#20460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_to_sparse#20460, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 90
# arguments: #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 91
# arguments: #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 93
# arguments: #D_stored#20451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#20452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20453 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#20337_stored#20454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_size#20449 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20320_size#20450 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_est#20455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_da81b71a357340898e355e723c073451

# block kernel 94
# arguments: ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_nnz_count#20447 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#20320_nnz_count#20447_local#25090 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G, ##active#20320_nnz_count#20447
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

# block kernel 95
# arguments: ##active#20320_stored#20456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_stored#20457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#20320_size#20458 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#20320_size#20459 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_to_sparse#20460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_to_sparse#20460, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_73826ff116e34b95b0d5d4f53c94d529

# block kernel 96
# arguments: #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
# reuses kernel_46ce73a087744d04a48d6add4a5fb93b

# block kernel 97
# arguments: ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 98
# arguments: ##active#20320_use_dense#20448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_in_dense#20446, ##active#20320_use_dense#20448, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, D, G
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

# block kernel 99
# arguments: #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20338 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#20338_local#25257 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_in_dense#20446, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, #changed#20338, D, G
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

# block kernel 100
# arguments: ##active#20320_alt#20443 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#20319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_alt#20462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#20337 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#20473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#20486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#20320 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#20338 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#20338_local#25302 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_new_new#20337_alt#20462, ##D_new_new#20337_in_dense#20465, ##active#20320_alt#20443, ##active#20320_in_dense#20446, #D_new_new#20337, #D_prev#20319, #G_stored#20473, #G_stored#20486, #active#20320, #changed#20338, D, G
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

# block kernel 101
# arguments: ##active#20320_in_dense#20446 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#20320_in_alt#20461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_in_dense#20465, ##active#20320_in_alt#20461, D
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

# block kernel 102
# arguments: ##D_new_new#20337_in_dense#20465 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#20337_in_alt#20493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#20337_in_alt#20493, D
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
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local nS0, nG0, D_new, D, _ok_20311, _condition_20312, __ok_20311_local_20518, _delta_20279, _start_20280, __start_20280_local_20535, _init_arg_20282, _init_arg_20283, _D_bucket_20281, _ok_20290, _condition_20310, __delta_20279_local_20593, __ok_20290_local_20596, _D_reached_20295, _bucket_20291, _remaining_20292, _condition_20298, _init_arg_20323, _init_arg_20324, _active_20314, __active_20314_nnz_count_20349, _init_arg_20327, _init_arg_20328, __D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, _init_arg_20346, _init_arg_20347, __active_20314_alt_20345, _init_arg_20363, _init_arg_20364, ___D_reached_20295_new_20321_alt_20362, _G_stored_20373, _G_stored_20386, _lo_20293, _hi_20294, __D_bucket_20281_prev_20313, _changed_20322, __active_20314_in_dense_20348, ___D_reached_20295_new_20321_in_dense_20365, __lo_20293_local_20714, __hi_20294_local_20717, ___active_20314_nnz_count_20349_local_20720, ___D_reached_20295_new_20321_size_20368, ___D_reached_20295_new_20321_size_20369, __active_20314_stored_20370, __active_20314_stored_20371, _G_size_20372, ___D_reached_20295_new_20321_est_20374, ___D_reached_20295_new_20321_use_dense_20367, ____D_reached_20295_new_20321_nnz_count_20366_local_20864, ___D_reached_20295_new_20321_stored_20375, ___D_reached_20295_new_20321_stored_20376, ___D_reached_20295_new_20321_size_20377, ___D_reached_20295_new_20321_size_20378, ___D_reached_20295_new_20321_to_sparse_20379, ___D_reached_20295_new_20321_size_20381, ___D_reached_20295_new_20321_size_20382, ___active_20314_alt_20345_size_20383, ___active_20314_alt_20345_stored_20384, _G_size_20385, ___D_reached_20295_new_20321_est_20387, ___D_reached_20295_new_20321_use_dense_20380, ____D_reached_20295_new_20321_nnz_count_20366_local_21165, ___D_reached_20295_new_20321_stored_20388, ___D_reached_20295_new_20321_stored_20389, ___D_reached_20295_new_20321_size_20390, ___D_reached_20295_new_20321_size_20391, ___D_reached_20295_new_20321_to_sparse_20392, __active_20314_size_20351, __active_20314_size_20352, ___D_reached_20295_new_20321_stored_20353, ___D_reached_20295_new_20321_stored_20354, __active_20314_est_20355, __active_20314_use_dense_20350, __lo_20293_local_21605, __hi_20294_local_21608, ___active_20314_nnz_count_20349_local_21611, __active_20314_stored_20356, __active_20314_stored_20357, __active_20314_size_20358, __active_20314_size_20359, __active_20314_to_sparse_20360, __lo_20293_local_21662, __hi_20294_local_21665, __lo_20293_local_21876, __hi_20294_local_21879, ___active_20314_nnz_count_20349_local_21882, __lo_20293_local_21933, __hi_20294_local_21936, __lo_20293_local_22095, __hi_20294_local_22098, __changed_20322_local_22101, __lo_20293_local_22156, __hi_20294_local_22159, __changed_20322_local_22162, __active_20314_in_alt_20361, ___D_reached_20295_new_20321_in_alt_20393, ____D_reached_20295_new_20321_nnz_count_20366_local_22233, __bucket_20291_local_22272, __start_20280_local_22275, __delta_20279_local_22278, __remaining_20292_local_22281, _G_L_20284, _G_H_20287, __delta_20279_local_20631, _D_reached_20303, _bucket_20299, _remaining_20300, _condition_20309, _init_arg_20331, _init_arg_20332, _active_20316, __active_20316_nnz_count_20398, _init_arg_20335, _init_arg_20336, __D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, _init_arg_20395, _init_arg_20396, __active_20316_alt_20394, _init_arg_20412, _init_arg_20413, ___D_reached_20303_new_20329_alt_20411, __G_L_20284_stored_20422, __G_L_20284_stored_20435, _lo_20301, _hi_20302, __D_bucket_20281_prev_20315, _changed_20330, __active_20316_in_dense_20397, ___D_reached_20303_new_20329_in_dense_20414, __lo_20301_local_22372, __hi_20302_local_22375, ___active_20316_nnz_count_20398_local_22378, ___D_reached_20303_new_20329_size_20417, ___D_reached_20303_new_20329_size_20418, __active_20316_stored_20419, __active_20316_stored_20420, __G_L_20284_size_20421, ___D_reached_20303_new_20329_est_20423, ___D_reached_20303_new_20329_use_dense_20416, ____D_reached_20303_new_20329_nnz_count_20415_local_22538, ___D_reached_20303_new_20329_stored_20424, ___D_reached_20303_new_20329_stored_20425, ___D_reached_20303_new_20329_size_20426, ___D_reached_20303_new_20329_size_20427, ___D_reached_20303_new_20329_to_sparse_20428, ___D_reached_20303_new_20329_size_20430, ___D_reached_20303_new_20329_size_20431, ___active_20316_alt_20394_size_20432, ___active_20316_alt_20394_stored_20433, __G_L_20284_size_20434, ___D_reached_20303_new_20329_est_20436, ___D_reached_20303_new_20329_use_dense_20429, ____D_reached_20303_new_20329_nnz_count_20415_local_22863, ___D_reached_20303_new_20329_stored_20437, ___D_reached_20303_new_20329_stored_20438, ___D_reached_20303_new_20329_size_20439, ___D_reached_20303_new_20329_size_20440, ___D_reached_20303_new_20329_to_sparse_20441, __active_20316_size_20400, __active_20316_size_20401, ___D_reached_20303_new_20329_stored_20402, ___D_reached_20303_new_20329_stored_20403, __active_20316_est_20404, __active_20316_use_dense_20399, __lo_20301_local_23339, __hi_20302_local_23342, ___active_20316_nnz_count_20398_local_23345, __active_20316_stored_20405, __active_20316_stored_20406, __active_20316_size_20407, __active_20316_size_20408, __active_20316_to_sparse_20409, __lo_20301_local_23400, __hi_20302_local_23403, __lo_20301_local_23630, __hi_20302_local_23633, ___active_20316_nnz_count_20398_local_23636, __lo_20301_local_23691, __hi_20302_local_23694, __lo_20301_local_23865, __hi_20302_local_23868, __changed_20330_local_23871, __lo_20301_local_23930, __hi_20302_local_23933, __changed_20330_local_23936, __active_20316_in_alt_20410, ___D_reached_20303_new_20329_in_alt_20442, ____D_reached_20303_new_20329_nnz_count_20415_local_24023, _D_reached_heavy_20306, __lo_20301_local_24085, __hi_20302_local_24088, __bucket_20299_local_24091, __start_20280_local_24094, __delta_20279_local_24097, __remaining_20300_local_24100, _active_20320, _D_prev_20319, __active_20320_nnz_count_20447, ___active_20320_nnz_count_20447_local_20564, _init_arg_20343, _init_arg_20344, _D_new_new_20337, __D_new_new_20337_nnz_count_20466, _changed_20338, _init_arg_20444, _init_arg_20445, __active_20320_alt_20443, __active_20320_in_dense_20446, _init_arg_20463, _init_arg_20464, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, _G_stored_20473, _G_stored_20486, __D_new_new_20337_size_20468, __D_new_new_20337_size_20469, __active_20320_stored_20470, __active_20320_stored_20471, _G_size_20472, __D_new_new_20337_est_20474, __D_new_new_20337_use_dense_20467, ___D_new_new_20337_nnz_count_20466_local_24282, __D_new_new_20337_stored_20475, __D_new_new_20337_stored_20476, __D_new_new_20337_size_20477, __D_new_new_20337_size_20478, __D_new_new_20337_to_sparse_20479, __D_new_new_20337_size_20481, __D_new_new_20337_size_20482, ___active_20320_alt_20443_size_20483, ___active_20320_alt_20443_stored_20484, _G_size_20485, __D_new_new_20337_est_20487, __D_new_new_20337_use_dense_20480, ___D_new_new_20337_nnz_count_20466_local_24523, __D_new_new_20337_stored_20488, __D_new_new_20337_stored_20489, __D_new_new_20337_size_20490, __D_new_new_20337_size_20491, __D_new_new_20337_to_sparse_20492, __active_20320_size_20449, __active_20320_size_20450, _D_stored_20451, _D_stored_20452, __D_new_new_20337_stored_20453, __D_new_new_20337_stored_20454, __active_20320_est_20455, __active_20320_use_dense_20448, ___active_20320_nnz_count_20447_local_24877, __active_20320_stored_20456, __active_20320_stored_20457, __active_20320_size_20458, __active_20320_size_20459, __active_20320_to_sparse_20460, ___active_20320_nnz_count_20447_local_25090, __changed_20338_local_25257, __changed_20338_local_25302, __active_20320_in_alt_20461, __D_new_new_20337_in_alt_20493
    glam_args = (G, S, )
    nS0 = glam_size(S, 0)
    nG0 = glam_size(G, 0)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nS0[]) * Int(nG0[]))), Int(nG0[])), Int(nS0[])))
    nG0 = glam_release!(nG0, glam_args)
    nS0 = glam_release!(nS0, glam_args)
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_20311 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_20312 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_20311_local_20518 = Finch.Scalar{true, Bool}(true)
    (_condition_20312, D, D_new, G, ) = kernel_05adbcf9a3b1452ba86221677b1fd26b(S, G, D_new, D, _ok_20311, _condition_20312, __ok_20311_local_20518, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_20311_local_20518 = glam_release!(__ok_20311_local_20518, glam_args)
    _ok_20311 = glam_release!(_ok_20311, glam_args)
    if _condition_20312[]
        _condition_20312 = glam_release!(_condition_20312, glam_args)
        _delta_20279 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_20280 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_20280_local_20535 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_20279, _start_20280, D, G, ) = kernel_dbd6cdb71d684df1ae765c1ba3b119d0(D, G, _delta_20279, _start_20280, __start_20280_local_20535, finch_size(D, 0), finch_size(D, 1))
        __start_20280_local_20535 = glam_release!(__start_20280_local_20535, glam_args)
        D_new = glam_release!(D_new, glam_args)
        _init_arg_20282 = glam_size(D, 0)
        _init_arg_20283 = glam_size(D, 1)
        _D_bucket_20281 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20282[]) * Int(_init_arg_20283[]))), Int(_init_arg_20283[])), Int(_init_arg_20282[])))
        _ok_20290 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_20310 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_20279_local_20593 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_20290_local_20596 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_20281, _condition_20310, _delta_20279, _init_arg_20282, _init_arg_20283, _start_20280, D, G, ) = kernel_933b159ffdc842ac92c0002987573e22(G, _delta_20279, _D_bucket_20281, _init_arg_20282, _init_arg_20283, _start_20280, D, _ok_20290, _condition_20310, __delta_20279_local_20593, __ok_20290_local_20596, finch_size(G, 0), finch_size(G, 1))
        __delta_20279_local_20593 = glam_release!(__delta_20279_local_20593, glam_args)
        __ok_20290_local_20596 = glam_release!(__ok_20290_local_20596, glam_args)
        _ok_20290 = glam_release!(_ok_20290, glam_args)
        if _condition_20310[]
            _condition_20310 = glam_release!(_condition_20310, glam_args)
            _D_reached_20295 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20282[]) * Int(_init_arg_20283[]))), Int(_init_arg_20283[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20282[]) + 1)), zeros(Bool, Int(_init_arg_20282[]) * Int(_init_arg_20283[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20282[])))
            _init_arg_20282 = glam_release!(_init_arg_20282, glam_args)
            _init_arg_20283 = glam_release!(_init_arg_20283, glam_args)
            _bucket_20291 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_20292 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_20298 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_20281, _D_reached_20295, _bucket_20291, _condition_20298, _delta_20279, _start_20280, D, G, ) = kernel_a5e5ac563c1f46e3b3b4c03e13ecc3e0(_D_bucket_20281, _D_reached_20295, _delta_20279, _start_20280, D, G, _bucket_20291, _remaining_20292, _condition_20298)
            _remaining_20292 = glam_release!(_remaining_20292, glam_args)
            _init_arg_20323 = glam_size(_D_bucket_20281, 0)
            _init_arg_20324 = glam_size(_D_bucket_20281, 1)
            _D_bucket_20281 = glam_release!(_D_bucket_20281, glam_args)
            _active_20314 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20323[]) * Int(_init_arg_20324[]))), Int(_init_arg_20324[])), Int(_init_arg_20323[])))
            _init_arg_20323 = glam_release!(_init_arg_20323, glam_args)
            _init_arg_20324 = glam_release!(_init_arg_20324, glam_args)
            __active_20314_nnz_count_20349 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_20314_nnz_count_20349 = glam_release!(__active_20314_nnz_count_20349, glam_args)
            _init_arg_20327 = glam_size(_D_reached_20295, 0)
            _init_arg_20328 = glam_size(_D_reached_20295, 1)
            _D_reached_20295 = glam_release!(_D_reached_20295, glam_args)
            __D_reached_20295_new_20321 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20327[]) * Int(_init_arg_20328[]))), Int(_init_arg_20328[])), Int(_init_arg_20327[])))
            _init_arg_20327 = glam_release!(_init_arg_20327, glam_args)
            _init_arg_20328 = glam_release!(_init_arg_20328, glam_args)
            ___D_reached_20295_new_20321_nnz_count_20366 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_20346 = glam_size(_active_20314, 0)
            _init_arg_20347 = glam_size(_active_20314, 1)
            _active_20314 = glam_release!(_active_20314, glam_args)
            __active_20314_alt_20345 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20346[]) * Int(_init_arg_20347[]))), Int(_init_arg_20347[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20346[]) + 1)), zeros(Bool, Int(_init_arg_20346[]) * Int(_init_arg_20347[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20346[])))
            _init_arg_20346 = glam_release!(_init_arg_20346, glam_args)
            _init_arg_20347 = glam_release!(_init_arg_20347, glam_args)
            _init_arg_20363 = glam_size(__D_reached_20295_new_20321, 0)
            _init_arg_20364 = glam_size(__D_reached_20295_new_20321, 1)
            ___D_reached_20295_new_20321_alt_20362 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20363[]) * Int(_init_arg_20364[]))), Int(_init_arg_20364[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20363[]) + 1)), zeros(Bool, Int(_init_arg_20363[]) * Int(_init_arg_20364[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20363[])))
            _init_arg_20363 = glam_release!(_init_arg_20363, glam_args)
            _init_arg_20364 = glam_release!(_init_arg_20364, glam_args)
            _G_stored_20373 = glam_dimension_size(G, 1)
            _G_stored_20386 = glam_dimension_size(G, 1)
            while _condition_20298[]
                _condition_20298 = glam_release!(_condition_20298, glam_args)
                _lo_20293 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20294 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_20314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_20281_prev_20313 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_20322 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_20314_in_dense_20348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_20295_new_20321_in_dense_20365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_20314_nnz_count_20349 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __lo_20293_local_20714 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_20294_local_20717 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_20314_nnz_count_20349_local_20720 = Finch.Scalar{0, Int64}(0)
                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_dense_20348, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _changed_20322, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_nnz_count_20349, ) = kernel_d44f4f8ef07a4bc8b81d44fbdb10cf7f(_start_20280, _bucket_20291, _delta_20279, D, ___D_reached_20295_new_20321_alt_20362, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, G, _lo_20293, _hi_20294, _active_20314, __D_bucket_20281_prev_20313, _changed_20322, __active_20314_in_dense_20348, ___D_reached_20295_new_20321_in_dense_20365, __active_20314_nnz_count_20349, __lo_20293_local_20714, __hi_20294_local_20717, ___active_20314_nnz_count_20349_local_20720, finch_size(D, 0), finch_size(D, 1))
                ___active_20314_nnz_count_20349_local_20720 = glam_release!(___active_20314_nnz_count_20349_local_20720, glam_args)
                __hi_20294_local_20717 = glam_release!(__hi_20294_local_20717, glam_args)
                __lo_20293_local_20714 = glam_release!(__lo_20293_local_20714, glam_args)
                while _changed_20322[]
                    _changed_20322 = glam_release!(_changed_20322, glam_args)
                    ___D_reached_20295_new_20321_in_dense_20365 = glam_release!(___D_reached_20295_new_20321_in_dense_20365, glam_args)
                    if __active_20314_in_dense_20348[]
                        __active_20314_in_dense_20348 = glam_release!(__active_20314_in_dense_20348, glam_args)
                        ___D_reached_20295_new_20321_size_20368 = glam_size(__D_reached_20295_new_20321, 0)
                        ___D_reached_20295_new_20321_size_20369 = glam_size(__D_reached_20295_new_20321, 1)
                        __active_20314_stored_20370 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 0)
                        __active_20314_stored_20371 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 1)
                        _G_size_20372 = glam_size(G, 0)
                        ___D_reached_20295_new_20321_est_20374 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_20295_new_20321_use_dense_20367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_e5327e9e8123409aa700008b843c8d89(__active_20314_stored_20370, __active_20314_stored_20371, _G_size_20372, _G_stored_20373, ___D_reached_20295_new_20321_size_20368, ___D_reached_20295_new_20321_size_20369, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_est_20374, ___D_reached_20295_new_20321_use_dense_20367)
                        ___D_reached_20295_new_20321_est_20374 = glam_release!(___D_reached_20295_new_20321_est_20374, glam_args)
                        ___D_reached_20295_new_20321_size_20368 = glam_release!(___D_reached_20295_new_20321_size_20368, glam_args)
                        ___D_reached_20295_new_20321_size_20369 = glam_release!(___D_reached_20295_new_20321_size_20369, glam_args)
                        __active_20314_stored_20370 = glam_release!(__active_20314_stored_20370, glam_args)
                        __active_20314_stored_20371 = glam_release!(__active_20314_stored_20371, glam_args)
                        _G_size_20372 = glam_release!(_G_size_20372, glam_args)
                        if ___D_reached_20295_new_20321_use_dense_20367[]
                            ___D_reached_20295_new_20321_nnz_count_20366 = glam_release!(___D_reached_20295_new_20321_nnz_count_20366, glam_args)
                            __D_reached_20295_new_20321 = glam_release!(__D_reached_20295_new_20321, glam_args)
                            __D_reached_20295_new_20321 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20314, 0), finch_size(G, 1), ))
                            ___D_reached_20295_new_20321_nnz_count_20366 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_20295_new_20321_nnz_count_20366_local_20864 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_nnz_count_20366, ) = kernel_7342f29c071f4fe3a402d7a9d402bb9d(_active_20314, G, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, __D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, ____D_reached_20295_new_20321_nnz_count_20366_local_20864, finch_size(_active_20314, 0), finch_size(_active_20314, 1), finch_size(G, 1))
                            ____D_reached_20295_new_20321_nnz_count_20366_local_20864 = glam_release!(____D_reached_20295_new_20321_nnz_count_20366_local_20864, glam_args)
                            ___D_reached_20295_new_20321_use_dense_20367 = glam_release!(___D_reached_20295_new_20321_use_dense_20367, glam_args)
                            ___D_reached_20295_new_20321_stored_20375 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 0)
                            ___D_reached_20295_new_20321_stored_20376 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 1)
                            ___D_reached_20295_new_20321_size_20377 = glam_size(__D_reached_20295_new_20321, 0)
                            ___D_reached_20295_new_20321_size_20378 = glam_size(__D_reached_20295_new_20321, 1)
                            ___D_reached_20295_new_20321_use_dense_20367 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_20295_new_20321_to_sparse_20379 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_to_sparse_20379, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_cbf6420c1f5c4f11b2dfc417a8157e01(___D_reached_20295_new_20321_stored_20375, ___D_reached_20295_new_20321_stored_20376, ___D_reached_20295_new_20321_size_20377, ___D_reached_20295_new_20321_size_20378, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_use_dense_20367, ___D_reached_20295_new_20321_to_sparse_20379)
                            ___D_reached_20295_new_20321_size_20377 = glam_release!(___D_reached_20295_new_20321_size_20377, glam_args)
                            ___D_reached_20295_new_20321_size_20378 = glam_release!(___D_reached_20295_new_20321_size_20378, glam_args)
                            ___D_reached_20295_new_20321_stored_20375 = glam_release!(___D_reached_20295_new_20321_stored_20375, glam_args)
                            ___D_reached_20295_new_20321_stored_20376 = glam_release!(___D_reached_20295_new_20321_stored_20376, glam_args)
                            if ___D_reached_20295_new_20321_to_sparse_20379[]
                                ___D_reached_20295_new_20321_to_sparse_20379 = glam_release!(___D_reached_20295_new_20321_to_sparse_20379, glam_args)
                                ___D_reached_20295_new_20321_alt_20362 = glam_release!(___D_reached_20295_new_20321_alt_20362, glam_args)
                                ___D_reached_20295_new_20321_alt_20362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1), ))
                                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_454585de662e45668f16afc9408e93e0(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_alt_20362, finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1))
                            else
                                ___D_reached_20295_new_20321_to_sparse_20379 = glam_release!(___D_reached_20295_new_20321_to_sparse_20379, glam_args)
                            end
                        else
                            ___D_reached_20295_new_20321_alt_20362 = glam_release!(___D_reached_20295_new_20321_alt_20362, glam_args)
                            ___D_reached_20295_new_20321_alt_20362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20314, 0), finch_size(G, 1), ))
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_ea7b6de153fe4d97bc6edef81a9c56db(_active_20314, G, ___D_reached_20295_new_20321_use_dense_20367, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, ___D_reached_20295_new_20321_alt_20362, finch_size(_active_20314, 0), finch_size(_active_20314, 1), finch_size(G, 1))
                        end
                        ___D_reached_20295_new_20321_in_dense_20365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_0bcf5f0a58b14179b9f9d50caa14d159(___D_reached_20295_new_20321_use_dense_20367, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_in_dense_20365)
                        ___D_reached_20295_new_20321_use_dense_20367 = glam_release!(___D_reached_20295_new_20321_use_dense_20367, glam_args)
                    else
                        __active_20314_in_dense_20348 = glam_release!(__active_20314_in_dense_20348, glam_args)
                        ___D_reached_20295_new_20321_size_20381 = glam_size(__D_reached_20295_new_20321, 0)
                        ___D_reached_20295_new_20321_size_20382 = glam_size(__D_reached_20295_new_20321, 1)
                        ___active_20314_alt_20345_size_20383 = glam_size(__active_20314_alt_20345, 0)
                        ___active_20314_alt_20345_stored_20384 = glam_dimension_size(__active_20314_alt_20345, 1)
                        _G_size_20385 = glam_size(G, 0)
                        ___D_reached_20295_new_20321_est_20387 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_20295_new_20321_use_dense_20380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_cf31e13b239746debb6757348cacdde2(___active_20314_alt_20345_size_20383, ___active_20314_alt_20345_stored_20384, _G_size_20385, _G_stored_20386, ___D_reached_20295_new_20321_size_20381, ___D_reached_20295_new_20321_size_20382, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_est_20387, ___D_reached_20295_new_20321_use_dense_20380)
                        ___D_reached_20295_new_20321_est_20387 = glam_release!(___D_reached_20295_new_20321_est_20387, glam_args)
                        ___D_reached_20295_new_20321_size_20381 = glam_release!(___D_reached_20295_new_20321_size_20381, glam_args)
                        ___D_reached_20295_new_20321_size_20382 = glam_release!(___D_reached_20295_new_20321_size_20382, glam_args)
                        ___active_20314_alt_20345_size_20383 = glam_release!(___active_20314_alt_20345_size_20383, glam_args)
                        ___active_20314_alt_20345_stored_20384 = glam_release!(___active_20314_alt_20345_stored_20384, glam_args)
                        _G_size_20385 = glam_release!(_G_size_20385, glam_args)
                        if ___D_reached_20295_new_20321_use_dense_20380[]
                            ___D_reached_20295_new_20321_nnz_count_20366 = glam_release!(___D_reached_20295_new_20321_nnz_count_20366, glam_args)
                            __D_reached_20295_new_20321 = glam_release!(__D_reached_20295_new_20321, glam_args)
                            __D_reached_20295_new_20321 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_20314_alt_20345, 0), finch_size(G, 1), ))
                            ___D_reached_20295_new_20321_nnz_count_20366 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_20295_new_20321_nnz_count_20366_local_21165 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_nnz_count_20366, ) = kernel_6a80f102a11f4a93bde8057a32c6eefb(__active_20314_alt_20345, G, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, __D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, ____D_reached_20295_new_20321_nnz_count_20366_local_21165, finch_size(__active_20314_alt_20345, 0), finch_size(__active_20314_alt_20345, 1), finch_size(G, 1))
                            ____D_reached_20295_new_20321_nnz_count_20366_local_21165 = glam_release!(____D_reached_20295_new_20321_nnz_count_20366_local_21165, glam_args)
                            ___D_reached_20295_new_20321_use_dense_20380 = glam_release!(___D_reached_20295_new_20321_use_dense_20380, glam_args)
                            ___D_reached_20295_new_20321_stored_20388 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 0)
                            ___D_reached_20295_new_20321_stored_20389 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 1)
                            ___D_reached_20295_new_20321_size_20390 = glam_size(__D_reached_20295_new_20321, 0)
                            ___D_reached_20295_new_20321_size_20391 = glam_size(__D_reached_20295_new_20321, 1)
                            ___D_reached_20295_new_20321_use_dense_20380 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_20295_new_20321_to_sparse_20392 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_to_sparse_20392, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_cbf6420c1f5c4f11b2dfc417a8157e01(___D_reached_20295_new_20321_stored_20388, ___D_reached_20295_new_20321_stored_20389, ___D_reached_20295_new_20321_size_20390, ___D_reached_20295_new_20321_size_20391, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_use_dense_20380, ___D_reached_20295_new_20321_to_sparse_20392)
                            ___D_reached_20295_new_20321_size_20390 = glam_release!(___D_reached_20295_new_20321_size_20390, glam_args)
                            ___D_reached_20295_new_20321_size_20391 = glam_release!(___D_reached_20295_new_20321_size_20391, glam_args)
                            ___D_reached_20295_new_20321_stored_20388 = glam_release!(___D_reached_20295_new_20321_stored_20388, glam_args)
                            ___D_reached_20295_new_20321_stored_20389 = glam_release!(___D_reached_20295_new_20321_stored_20389, glam_args)
                            if ___D_reached_20295_new_20321_to_sparse_20392[]
                                ___D_reached_20295_new_20321_to_sparse_20392 = glam_release!(___D_reached_20295_new_20321_to_sparse_20392, glam_args)
                                ___D_reached_20295_new_20321_alt_20362 = glam_release!(___D_reached_20295_new_20321_alt_20362, glam_args)
                                ___D_reached_20295_new_20321_alt_20362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1), ))
                                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_454585de662e45668f16afc9408e93e0(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_alt_20362, finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1))
                            else
                                ___D_reached_20295_new_20321_to_sparse_20392 = glam_release!(___D_reached_20295_new_20321_to_sparse_20392, glam_args)
                            end
                        else
                            ___D_reached_20295_new_20321_alt_20362 = glam_release!(___D_reached_20295_new_20321_alt_20362, glam_args)
                            ___D_reached_20295_new_20321_alt_20362 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_20314_alt_20345, 0), finch_size(G, 1), ))
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_3c5c45d2cd9146a885847df102cb761e(__active_20314_alt_20345, G, ___D_reached_20295_new_20321_use_dense_20380, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, ___D_reached_20295_new_20321_alt_20362, finch_size(__active_20314_alt_20345, 0), finch_size(__active_20314_alt_20345, 1), finch_size(G, 1))
                        end
                        ___D_reached_20295_new_20321_in_dense_20365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_0bcf5f0a58b14179b9f9d50caa14d159(___D_reached_20295_new_20321_use_dense_20380, ___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ___D_reached_20295_new_20321_in_dense_20365)
                        ___D_reached_20295_new_20321_use_dense_20380 = glam_release!(___D_reached_20295_new_20321_use_dense_20380, glam_args)
                    end
                    if ___D_reached_20295_new_20321_in_dense_20365[]
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_f61c82c2c4584909841ecb5f5602949f(D, __D_reached_20295_new_20321, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, G, finch_size(D, 0), finch_size(D, 1))
                        __active_20314_size_20351 = glam_size(_active_20314, 0)
                        __active_20314_size_20352 = glam_size(_active_20314, 1)
                        ___D_reached_20295_new_20321_stored_20353 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 0)
                        ___D_reached_20295_new_20321_stored_20354 = glam_nnz(__D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, 1)
                        __active_20314_est_20355 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_20314_use_dense_20350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_0345e61c634148a4b176d487b6df772c(___D_reached_20295_new_20321_stored_20353, ___D_reached_20295_new_20321_stored_20354, __active_20314_size_20351, __active_20314_size_20352, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_est_20355, __active_20314_use_dense_20350)
                        ___D_reached_20295_new_20321_stored_20353 = glam_release!(___D_reached_20295_new_20321_stored_20353, glam_args)
                        ___D_reached_20295_new_20321_stored_20354 = glam_release!(___D_reached_20295_new_20321_stored_20354, glam_args)
                        __active_20314_est_20355 = glam_release!(__active_20314_est_20355, glam_args)
                        __active_20314_size_20351 = glam_release!(__active_20314_size_20351, glam_args)
                        __active_20314_size_20352 = glam_release!(__active_20314_size_20352, glam_args)
                        if __active_20314_use_dense_20350[]
                            __active_20314_nnz_count_20349 = glam_release!(__active_20314_nnz_count_20349, glam_args)
                            _active_20314 = glam_release!(_active_20314, glam_args)
                            _active_20314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1), ))
                            __active_20314_nnz_count_20349 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_20293_local_21605 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20294_local_21608 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_20314_nnz_count_20349_local_21611 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_nnz_count_20349, ) = kernel_792aacc4d7e24bcaa6dd76c60d4c73e5(__D_reached_20295_new_20321, __D_bucket_20281_prev_20313, D, _lo_20293, _hi_20294, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, G, _active_20314, __active_20314_nnz_count_20349, __lo_20293_local_21605, __hi_20294_local_21608, ___active_20314_nnz_count_20349_local_21611, finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1))
                            ___active_20314_nnz_count_20349_local_21611 = glam_release!(___active_20314_nnz_count_20349_local_21611, glam_args)
                            __active_20314_use_dense_20350 = glam_release!(__active_20314_use_dense_20350, glam_args)
                            __hi_20294_local_21608 = glam_release!(__hi_20294_local_21608, glam_args)
                            __lo_20293_local_21605 = glam_release!(__lo_20293_local_21605, glam_args)
                            __active_20314_stored_20356 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 0)
                            __active_20314_stored_20357 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 1)
                            __active_20314_size_20358 = glam_size(_active_20314, 0)
                            __active_20314_size_20359 = glam_size(_active_20314, 1)
                            __active_20314_use_dense_20350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_20314_to_sparse_20360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_to_sparse_20360, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_9f7f4c8fe8734eeea533400a2a666478(__active_20314_stored_20356, __active_20314_stored_20357, __active_20314_size_20358, __active_20314_size_20359, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_use_dense_20350, __active_20314_to_sparse_20360)
                            __active_20314_size_20358 = glam_release!(__active_20314_size_20358, glam_args)
                            __active_20314_size_20359 = glam_release!(__active_20314_size_20359, glam_args)
                            __active_20314_stored_20356 = glam_release!(__active_20314_stored_20356, glam_args)
                            __active_20314_stored_20357 = glam_release!(__active_20314_stored_20357, glam_args)
                            if __active_20314_to_sparse_20360[]
                                __active_20314_to_sparse_20360 = glam_release!(__active_20314_to_sparse_20360, glam_args)
                                __active_20314_alt_20345 = glam_release!(__active_20314_alt_20345, glam_args)
                                __active_20314_alt_20345 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20314, 0), finch_size(_active_20314, 1), ))
                                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_10993a7562c24b458687093e8ecdfbf8(_active_20314, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_alt_20345, finch_size(_active_20314, 0), finch_size(_active_20314, 1))
                            else
                                __active_20314_to_sparse_20360 = glam_release!(__active_20314_to_sparse_20360, glam_args)
                            end
                        else
                            __active_20314_alt_20345 = glam_release!(__active_20314_alt_20345, glam_args)
                            __active_20314_alt_20345 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1), ))
                            __lo_20293_local_21662 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20294_local_21665 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_5ca5d8d9e1cf474e9a6db59f77408ff5(__D_reached_20295_new_20321, __D_bucket_20281_prev_20313, D, _lo_20293, _hi_20294, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _start_20280, G, __active_20314_alt_20345, __lo_20293_local_21662, __hi_20294_local_21665, finch_size(__D_reached_20295_new_20321, 0), finch_size(__D_reached_20295_new_20321, 1))
                            __hi_20294_local_21665 = glam_release!(__hi_20294_local_21665, glam_args)
                            __lo_20293_local_21662 = glam_release!(__lo_20293_local_21662, glam_args)
                        end
                    else
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_eed068a843af4a55bb265f2c4590f0d9(D, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, G, finch_size(D, 0), finch_size(D, 1))
                        __active_20314_size_20351 = glam_size(_active_20314, 0)
                        __active_20314_size_20352 = glam_size(_active_20314, 1)
                        ___D_reached_20295_new_20321_stored_20353 = glam_dimension_size(___D_reached_20295_new_20321_alt_20362, 0)
                        ___D_reached_20295_new_20321_stored_20354 = glam_dimension_size(___D_reached_20295_new_20321_alt_20362, 1)
                        __active_20314_est_20355 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_20314_use_dense_20350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_0345e61c634148a4b176d487b6df772c(___D_reached_20295_new_20321_stored_20353, ___D_reached_20295_new_20321_stored_20354, __active_20314_size_20351, __active_20314_size_20352, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_est_20355, __active_20314_use_dense_20350)
                        ___D_reached_20295_new_20321_stored_20353 = glam_release!(___D_reached_20295_new_20321_stored_20353, glam_args)
                        ___D_reached_20295_new_20321_stored_20354 = glam_release!(___D_reached_20295_new_20321_stored_20354, glam_args)
                        __active_20314_est_20355 = glam_release!(__active_20314_est_20355, glam_args)
                        __active_20314_size_20351 = glam_release!(__active_20314_size_20351, glam_args)
                        __active_20314_size_20352 = glam_release!(__active_20314_size_20352, glam_args)
                        if __active_20314_use_dense_20350[]
                            __active_20314_nnz_count_20349 = glam_release!(__active_20314_nnz_count_20349, glam_args)
                            _active_20314 = glam_release!(_active_20314, glam_args)
                            _active_20314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1), ))
                            __active_20314_nnz_count_20349 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_20293_local_21876 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20294_local_21879 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_20314_nnz_count_20349_local_21882 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_nnz_count_20349, ) = kernel_7c52f64e62484a76b86da2abe25a97cb(___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, D, _lo_20293, _hi_20294, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, G, _active_20314, __active_20314_nnz_count_20349, __lo_20293_local_21876, __hi_20294_local_21879, ___active_20314_nnz_count_20349_local_21882, finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1))
                            ___active_20314_nnz_count_20349_local_21882 = glam_release!(___active_20314_nnz_count_20349_local_21882, glam_args)
                            __active_20314_use_dense_20350 = glam_release!(__active_20314_use_dense_20350, glam_args)
                            __hi_20294_local_21879 = glam_release!(__hi_20294_local_21879, glam_args)
                            __lo_20293_local_21876 = glam_release!(__lo_20293_local_21876, glam_args)
                            __active_20314_stored_20356 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 0)
                            __active_20314_stored_20357 = glam_nnz(_active_20314, __active_20314_nnz_count_20349, 1)
                            __active_20314_size_20358 = glam_size(_active_20314, 0)
                            __active_20314_size_20359 = glam_size(_active_20314, 1)
                            __active_20314_use_dense_20350 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_20314_to_sparse_20360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_to_sparse_20360, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_9f7f4c8fe8734eeea533400a2a666478(__active_20314_stored_20356, __active_20314_stored_20357, __active_20314_size_20358, __active_20314_size_20359, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_use_dense_20350, __active_20314_to_sparse_20360)
                            __active_20314_size_20358 = glam_release!(__active_20314_size_20358, glam_args)
                            __active_20314_size_20359 = glam_release!(__active_20314_size_20359, glam_args)
                            __active_20314_stored_20356 = glam_release!(__active_20314_stored_20356, glam_args)
                            __active_20314_stored_20357 = glam_release!(__active_20314_stored_20357, glam_args)
                            if __active_20314_to_sparse_20360[]
                                __active_20314_to_sparse_20360 = glam_release!(__active_20314_to_sparse_20360, glam_args)
                                __active_20314_alt_20345 = glam_release!(__active_20314_alt_20345, glam_args)
                                __active_20314_alt_20345 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20314, 0), finch_size(_active_20314, 1), ))
                                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_10993a7562c24b458687093e8ecdfbf8(_active_20314, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_alt_20345, finch_size(_active_20314, 0), finch_size(_active_20314, 1))
                            else
                                __active_20314_to_sparse_20360 = glam_release!(__active_20314_to_sparse_20360, glam_args)
                            end
                        else
                            __active_20314_alt_20345 = glam_release!(__active_20314_alt_20345, glam_args)
                            __active_20314_alt_20345 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1), ))
                            __lo_20293_local_21933 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20294_local_21936 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_1a634af590a74a9fa77a5631859c43b4(___D_reached_20295_new_20321_alt_20362, __D_bucket_20281_prev_20313, D, _lo_20293, _hi_20294, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _start_20280, G, __active_20314_alt_20345, __lo_20293_local_21933, __hi_20294_local_21936, finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1))
                            __hi_20294_local_21936 = glam_release!(__hi_20294_local_21936, glam_args)
                            __lo_20293_local_21933 = glam_release!(__lo_20293_local_21933, glam_args)
                        end
                    end
                    __active_20314_in_dense_20348 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_dense_20348, __active_20314_use_dense_20350, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_93b4f79459ba4fb8baa4bf3a6b8740a4(__active_20314_use_dense_20350, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, __active_20314_in_dense_20348)
                    if __active_20314_use_dense_20350[]
                        __active_20314_use_dense_20350 = glam_release!(__active_20314_use_dense_20350, glam_args)
                        _changed_20322 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_20293_local_22095 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_20294_local_22098 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_20322_local_22101 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_dense_20348, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _changed_20322, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_f6f9af506c8c40e5a3b8f2b4f34928fb(_active_20314, D, _lo_20293, _hi_20294, __D_bucket_20281_prev_20313, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_dense_20348, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, G, _changed_20322, __lo_20293_local_22095, __hi_20294_local_22098, __changed_20322_local_22101, finch_size(_active_20314, 0), finch_size(_active_20314, 1))
                        __changed_20322_local_22101 = glam_release!(__changed_20322_local_22101, glam_args)
                        __hi_20294_local_22098 = glam_release!(__hi_20294_local_22098, glam_args)
                        __lo_20293_local_22095 = glam_release!(__lo_20293_local_22095, glam_args)
                    else
                        __active_20314_use_dense_20350 = glam_release!(__active_20314_use_dense_20350, glam_args)
                        _changed_20322 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_20293_local_22156 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_20294_local_22159 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_20322_local_22162 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_bucket_20281_prev_20313, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_dense_20348, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _changed_20322, _delta_20279, _hi_20294, _lo_20293, _start_20280, D, G, ) = kernel_b9036e14939a4dea9c659334e9708754(__active_20314_alt_20345, D, _lo_20293, _hi_20294, __D_bucket_20281_prev_20313, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_in_dense_20348, _G_stored_20373, _G_stored_20386, _active_20314, _bucket_20291, _delta_20279, _start_20280, G, _changed_20322, __lo_20293_local_22156, __hi_20294_local_22159, __changed_20322_local_22162, finch_size(__active_20314_alt_20345, 0), finch_size(__active_20314_alt_20345, 1))
                        __changed_20322_local_22162 = glam_release!(__changed_20322_local_22162, glam_args)
                        __hi_20294_local_22159 = glam_release!(__hi_20294_local_22159, glam_args)
                        __lo_20293_local_22156 = glam_release!(__lo_20293_local_22156, glam_args)
                    end
                end
                _changed_20322 = glam_release!(_changed_20322, glam_args)
                __active_20314_in_alt_20361 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_alt_20345, __active_20314_in_alt_20361, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, ) = kernel_36ab4029b12c47c297a57d6ef7a44139(__active_20314_in_dense_20348, ___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_dense_20365, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, __active_20314_in_alt_20361)
                __D_bucket_20281_prev_20313 = glam_release!(__D_bucket_20281_prev_20313, glam_args)
                __active_20314_in_dense_20348 = glam_release!(__active_20314_in_dense_20348, glam_args)
                __active_20314_nnz_count_20349 = glam_release!(__active_20314_nnz_count_20349, glam_args)
                _active_20314 = glam_release!(_active_20314, glam_args)
                _hi_20294 = glam_release!(_hi_20294, glam_args)
                _lo_20293 = glam_release!(_lo_20293, glam_args)
                if __active_20314_in_alt_20361[]
                    __active_20314_in_alt_20361 = glam_release!(__active_20314_in_alt_20361, glam_args)
                else
                    __active_20314_in_alt_20361 = glam_release!(__active_20314_in_alt_20361, glam_args)
                end
                ___D_reached_20295_new_20321_in_alt_20393 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_20295_new_20321_alt_20362, ___D_reached_20295_new_20321_in_alt_20393, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, ) = kernel_64f0476a4d854a4c975b716c278a235a(___D_reached_20295_new_20321_in_dense_20365, ___D_reached_20295_new_20321_alt_20362, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, ___D_reached_20295_new_20321_in_alt_20393)
                ___D_reached_20295_new_20321_in_dense_20365 = glam_release!(___D_reached_20295_new_20321_in_dense_20365, glam_args)
                if ___D_reached_20295_new_20321_in_alt_20393[]
                    ___D_reached_20295_new_20321_in_alt_20393 = glam_release!(___D_reached_20295_new_20321_in_alt_20393, glam_args)
                    ___D_reached_20295_new_20321_nnz_count_20366 = glam_release!(___D_reached_20295_new_20321_nnz_count_20366, glam_args)
                    __D_reached_20295_new_20321 = glam_release!(__D_reached_20295_new_20321, glam_args)
                    __D_reached_20295_new_20321 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1), ))
                    ___D_reached_20295_new_20321_nnz_count_20366 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ____D_reached_20295_new_20321_nnz_count_20366_local_22233 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_20295_new_20321_alt_20362, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, ___D_reached_20295_new_20321_nnz_count_20366, ) = kernel_8bd2bd6e399e4164aa96d63cd36d29a5(___D_reached_20295_new_20321_alt_20362, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _delta_20279, _start_20280, D, G, __D_reached_20295_new_20321, ___D_reached_20295_new_20321_nnz_count_20366, ____D_reached_20295_new_20321_nnz_count_20366_local_22233, finch_size(___D_reached_20295_new_20321_alt_20362, 0), finch_size(___D_reached_20295_new_20321_alt_20362, 1))
                    ____D_reached_20295_new_20321_nnz_count_20366_local_22233 = glam_release!(____D_reached_20295_new_20321_nnz_count_20366_local_22233, glam_args)
                else
                    ___D_reached_20295_new_20321_in_alt_20393 = glam_release!(___D_reached_20295_new_20321_in_alt_20393, glam_args)
                end
                _remaining_20292 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20298 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_20291_local_22272 = Finch.Scalar{0, Int64}(0)
                __start_20280_local_22275 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_20279_local_22278 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_20292_local_22281 = Finch.Scalar{0, Int64}(0)
                (___D_reached_20295_new_20321_alt_20362, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, _bucket_20291, _condition_20298, _delta_20279, _start_20280, D, G, ) = kernel_b28e308c08e8469e9cb863ccec89ce2e(_bucket_20291, D, _start_20280, _delta_20279, ___D_reached_20295_new_20321_alt_20362, __D_reached_20295_new_20321, __active_20314_alt_20345, _G_stored_20373, _G_stored_20386, G, _remaining_20292, _condition_20298, __bucket_20291_local_22272, __start_20280_local_22275, __delta_20279_local_22278, __remaining_20292_local_22281, finch_size(D, 0), finch_size(D, 1))
                __bucket_20291_local_22272 = glam_release!(__bucket_20291_local_22272, glam_args)
                __delta_20279_local_22278 = glam_release!(__delta_20279_local_22278, glam_args)
                __remaining_20292_local_22281 = glam_release!(__remaining_20292_local_22281, glam_args)
                __start_20280_local_22275 = glam_release!(__start_20280_local_22275, glam_args)
                _remaining_20292 = glam_release!(_remaining_20292, glam_args)
            end
            _condition_20298 = glam_release!(_condition_20298, glam_args)
            ___D_reached_20295_new_20321_alt_20362 = glam_release!(___D_reached_20295_new_20321_alt_20362, glam_args)
            ___D_reached_20295_new_20321_nnz_count_20366 = glam_release!(___D_reached_20295_new_20321_nnz_count_20366, glam_args)
            __D_reached_20295_new_20321 = glam_release!(__D_reached_20295_new_20321, glam_args)
            __active_20314_alt_20345 = glam_release!(__active_20314_alt_20345, glam_args)
            _G_stored_20373 = glam_release!(_G_stored_20373, glam_args)
            _G_stored_20386 = glam_release!(_G_stored_20386, glam_args)
            _bucket_20291 = glam_release!(_bucket_20291, glam_args)
            _delta_20279 = glam_release!(_delta_20279, glam_args)
            _start_20280 = glam_release!(_start_20280, glam_args)
        else
            _condition_20310 = glam_release!(_condition_20310, glam_args)
            _G_L_20284 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_20287 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_20279_local_20631 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_20281, _G_H_20287, _G_L_20284, _delta_20279, _init_arg_20282, _init_arg_20283, _start_20280, D, ) = kernel_212be8d9cc774c22ba9cc4c446e98a49(_delta_20279, G, _D_bucket_20281, _init_arg_20282, _init_arg_20283, _start_20280, D, _G_L_20284, _G_H_20287, __delta_20279_local_20631, finch_size(G, 0), finch_size(G, 1))
            __delta_20279_local_20631 = glam_release!(__delta_20279_local_20631, glam_args)
            _D_reached_20303 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20282[]) * Int(_init_arg_20283[]))), Int(_init_arg_20283[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20282[]) + 1)), zeros(Bool, Int(_init_arg_20282[]) * Int(_init_arg_20283[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20282[])))
            _init_arg_20282 = glam_release!(_init_arg_20282, glam_args)
            _init_arg_20283 = glam_release!(_init_arg_20283, glam_args)
            _bucket_20299 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_20300 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_20309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_20281, _D_reached_20303, _G_H_20287, _G_L_20284, _bucket_20299, _condition_20309, _delta_20279, _start_20280, D, ) = kernel_7b6f4b87083543d98c5c2883af8d3741(_D_bucket_20281, _D_reached_20303, _G_H_20287, _G_L_20284, _delta_20279, _start_20280, D, _bucket_20299, _remaining_20300, _condition_20309)
            _remaining_20300 = glam_release!(_remaining_20300, glam_args)
            _init_arg_20331 = glam_size(_D_bucket_20281, 0)
            _init_arg_20332 = glam_size(_D_bucket_20281, 1)
            _D_bucket_20281 = glam_release!(_D_bucket_20281, glam_args)
            _active_20316 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20331[]) * Int(_init_arg_20332[]))), Int(_init_arg_20332[])), Int(_init_arg_20331[])))
            _init_arg_20331 = glam_release!(_init_arg_20331, glam_args)
            _init_arg_20332 = glam_release!(_init_arg_20332, glam_args)
            __active_20316_nnz_count_20398 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_20316_nnz_count_20398 = glam_release!(__active_20316_nnz_count_20398, glam_args)
            _init_arg_20335 = glam_size(_D_reached_20303, 0)
            _init_arg_20336 = glam_size(_D_reached_20303, 1)
            _D_reached_20303 = glam_release!(_D_reached_20303, glam_args)
            __D_reached_20303_new_20329 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20335[]) * Int(_init_arg_20336[]))), Int(_init_arg_20336[])), Int(_init_arg_20335[])))
            _init_arg_20335 = glam_release!(_init_arg_20335, glam_args)
            _init_arg_20336 = glam_release!(_init_arg_20336, glam_args)
            ___D_reached_20303_new_20329_nnz_count_20415 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_20395 = glam_size(_active_20316, 0)
            _init_arg_20396 = glam_size(_active_20316, 1)
            _active_20316 = glam_release!(_active_20316, glam_args)
            __active_20316_alt_20394 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20395[]) * Int(_init_arg_20396[]))), Int(_init_arg_20396[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20395[]) + 1)), zeros(Bool, Int(_init_arg_20395[]) * Int(_init_arg_20396[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20395[])))
            _init_arg_20395 = glam_release!(_init_arg_20395, glam_args)
            _init_arg_20396 = glam_release!(_init_arg_20396, glam_args)
            _init_arg_20412 = glam_size(__D_reached_20303_new_20329, 0)
            _init_arg_20413 = glam_size(__D_reached_20303_new_20329, 1)
            ___D_reached_20303_new_20329_alt_20411 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20412[]) * Int(_init_arg_20413[]))), Int(_init_arg_20413[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20412[]) + 1)), zeros(Bool, Int(_init_arg_20412[]) * Int(_init_arg_20413[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20412[])))
            _init_arg_20412 = glam_release!(_init_arg_20412, glam_args)
            _init_arg_20413 = glam_release!(_init_arg_20413, glam_args)
            __G_L_20284_stored_20422 = glam_dimension_size(_G_L_20284, 1)
            __G_L_20284_stored_20435 = glam_dimension_size(_G_L_20284, 1)
            while _condition_20309[]
                _condition_20309 = glam_release!(_condition_20309, glam_args)
                _lo_20301 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_20302 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _active_20316 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_20281_prev_20315 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_20330 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_20316_in_dense_20397 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                ___D_reached_20303_new_20329_in_dense_20414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_20316_nnz_count_20398 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __lo_20301_local_22372 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_20302_local_22375 = Finch.Scalar{0.0, Float64}(0.0)
                ___active_20316_nnz_count_20398_local_22378 = Finch.Scalar{0, Int64}(0)
                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_dense_20397, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _changed_20330, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_nnz_count_20398, ) = kernel_de8484acdedd4a6cae9e6745a13a52a3(_start_20280, _bucket_20299, _delta_20279, D, ___D_reached_20303_new_20329_alt_20411, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _lo_20301, _hi_20302, _active_20316, __D_bucket_20281_prev_20315, _changed_20330, __active_20316_in_dense_20397, ___D_reached_20303_new_20329_in_dense_20414, __active_20316_nnz_count_20398, __lo_20301_local_22372, __hi_20302_local_22375, ___active_20316_nnz_count_20398_local_22378, finch_size(D, 0), finch_size(D, 1))
                ___active_20316_nnz_count_20398_local_22378 = glam_release!(___active_20316_nnz_count_20398_local_22378, glam_args)
                __hi_20302_local_22375 = glam_release!(__hi_20302_local_22375, glam_args)
                __lo_20301_local_22372 = glam_release!(__lo_20301_local_22372, glam_args)
                while _changed_20330[]
                    _changed_20330 = glam_release!(_changed_20330, glam_args)
                    ___D_reached_20303_new_20329_in_dense_20414 = glam_release!(___D_reached_20303_new_20329_in_dense_20414, glam_args)
                    if __active_20316_in_dense_20397[]
                        __active_20316_in_dense_20397 = glam_release!(__active_20316_in_dense_20397, glam_args)
                        ___D_reached_20303_new_20329_size_20417 = glam_size(__D_reached_20303_new_20329, 0)
                        ___D_reached_20303_new_20329_size_20418 = glam_size(__D_reached_20303_new_20329, 1)
                        __active_20316_stored_20419 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 0)
                        __active_20316_stored_20420 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 1)
                        __G_L_20284_size_20421 = glam_size(_G_L_20284, 0)
                        ___D_reached_20303_new_20329_est_20423 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_20303_new_20329_use_dense_20416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_0dd9750de59644108a3bc65f787ade9a(__active_20316_stored_20419, __active_20316_stored_20420, __G_L_20284_size_20421, __G_L_20284_stored_20422, ___D_reached_20303_new_20329_size_20417, ___D_reached_20303_new_20329_size_20418, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_est_20423, ___D_reached_20303_new_20329_use_dense_20416)
                        ___D_reached_20303_new_20329_est_20423 = glam_release!(___D_reached_20303_new_20329_est_20423, glam_args)
                        ___D_reached_20303_new_20329_size_20417 = glam_release!(___D_reached_20303_new_20329_size_20417, glam_args)
                        ___D_reached_20303_new_20329_size_20418 = glam_release!(___D_reached_20303_new_20329_size_20418, glam_args)
                        __G_L_20284_size_20421 = glam_release!(__G_L_20284_size_20421, glam_args)
                        __active_20316_stored_20419 = glam_release!(__active_20316_stored_20419, glam_args)
                        __active_20316_stored_20420 = glam_release!(__active_20316_stored_20420, glam_args)
                        if ___D_reached_20303_new_20329_use_dense_20416[]
                            ___D_reached_20303_new_20329_nnz_count_20415 = glam_release!(___D_reached_20303_new_20329_nnz_count_20415, glam_args)
                            __D_reached_20303_new_20329 = glam_release!(__D_reached_20303_new_20329, glam_args)
                            __D_reached_20303_new_20329 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20316, 0), finch_size(_G_L_20284, 1), ))
                            ___D_reached_20303_new_20329_nnz_count_20415 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_20303_new_20329_nnz_count_20415_local_22538 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_nnz_count_20415, ) = kernel_e1a8102de25f410e8da82b31dfd865de(_active_20316, _G_L_20284, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, ____D_reached_20303_new_20329_nnz_count_20415_local_22538, finch_size(_active_20316, 0), finch_size(_active_20316, 1), finch_size(_G_L_20284, 1))
                            ____D_reached_20303_new_20329_nnz_count_20415_local_22538 = glam_release!(____D_reached_20303_new_20329_nnz_count_20415_local_22538, glam_args)
                            ___D_reached_20303_new_20329_use_dense_20416 = glam_release!(___D_reached_20303_new_20329_use_dense_20416, glam_args)
                            ___D_reached_20303_new_20329_stored_20424 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 0)
                            ___D_reached_20303_new_20329_stored_20425 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 1)
                            ___D_reached_20303_new_20329_size_20426 = glam_size(__D_reached_20303_new_20329, 0)
                            ___D_reached_20303_new_20329_size_20427 = glam_size(__D_reached_20303_new_20329, 1)
                            ___D_reached_20303_new_20329_use_dense_20416 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_20303_new_20329_to_sparse_20428 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_to_sparse_20428, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_79bdd405808e4613ba4f2c33791ed5d2(___D_reached_20303_new_20329_stored_20424, ___D_reached_20303_new_20329_stored_20425, ___D_reached_20303_new_20329_size_20426, ___D_reached_20303_new_20329_size_20427, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_use_dense_20416, ___D_reached_20303_new_20329_to_sparse_20428)
                            ___D_reached_20303_new_20329_size_20426 = glam_release!(___D_reached_20303_new_20329_size_20426, glam_args)
                            ___D_reached_20303_new_20329_size_20427 = glam_release!(___D_reached_20303_new_20329_size_20427, glam_args)
                            ___D_reached_20303_new_20329_stored_20424 = glam_release!(___D_reached_20303_new_20329_stored_20424, glam_args)
                            ___D_reached_20303_new_20329_stored_20425 = glam_release!(___D_reached_20303_new_20329_stored_20425, glam_args)
                            if ___D_reached_20303_new_20329_to_sparse_20428[]
                                ___D_reached_20303_new_20329_to_sparse_20428 = glam_release!(___D_reached_20303_new_20329_to_sparse_20428, glam_args)
                                ___D_reached_20303_new_20329_alt_20411 = glam_release!(___D_reached_20303_new_20329_alt_20411, glam_args)
                                ___D_reached_20303_new_20329_alt_20411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1), ))
                                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_3ccf05150ed748e0a8c32917b14d2d8e(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_alt_20411, finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1))
                            else
                                ___D_reached_20303_new_20329_to_sparse_20428 = glam_release!(___D_reached_20303_new_20329_to_sparse_20428, glam_args)
                            end
                        else
                            ___D_reached_20303_new_20329_alt_20411 = glam_release!(___D_reached_20303_new_20329_alt_20411, glam_args)
                            ___D_reached_20303_new_20329_alt_20411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20316, 0), finch_size(_G_L_20284, 1), ))
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_2f2ab7b384f1424291cdfdb01c6da59f(_active_20316, _G_L_20284, ___D_reached_20303_new_20329_use_dense_20416, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_alt_20411, finch_size(_active_20316, 0), finch_size(_active_20316, 1), finch_size(_G_L_20284, 1))
                        end
                        ___D_reached_20303_new_20329_in_dense_20414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_51557f36c8544e24b7b967160c657291(___D_reached_20303_new_20329_use_dense_20416, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_in_dense_20414)
                        ___D_reached_20303_new_20329_use_dense_20416 = glam_release!(___D_reached_20303_new_20329_use_dense_20416, glam_args)
                    else
                        __active_20316_in_dense_20397 = glam_release!(__active_20316_in_dense_20397, glam_args)
                        ___D_reached_20303_new_20329_size_20430 = glam_size(__D_reached_20303_new_20329, 0)
                        ___D_reached_20303_new_20329_size_20431 = glam_size(__D_reached_20303_new_20329, 1)
                        ___active_20316_alt_20394_size_20432 = glam_size(__active_20316_alt_20394, 0)
                        ___active_20316_alt_20394_stored_20433 = glam_dimension_size(__active_20316_alt_20394, 1)
                        __G_L_20284_size_20434 = glam_size(_G_L_20284, 0)
                        ___D_reached_20303_new_20329_est_20436 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        ___D_reached_20303_new_20329_use_dense_20429 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_86e14f37fb234195b51f91312149f3a0(___active_20316_alt_20394_size_20432, ___active_20316_alt_20394_stored_20433, __G_L_20284_size_20434, __G_L_20284_stored_20435, ___D_reached_20303_new_20329_size_20430, ___D_reached_20303_new_20329_size_20431, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_est_20436, ___D_reached_20303_new_20329_use_dense_20429)
                        ___D_reached_20303_new_20329_est_20436 = glam_release!(___D_reached_20303_new_20329_est_20436, glam_args)
                        ___D_reached_20303_new_20329_size_20430 = glam_release!(___D_reached_20303_new_20329_size_20430, glam_args)
                        ___D_reached_20303_new_20329_size_20431 = glam_release!(___D_reached_20303_new_20329_size_20431, glam_args)
                        ___active_20316_alt_20394_size_20432 = glam_release!(___active_20316_alt_20394_size_20432, glam_args)
                        ___active_20316_alt_20394_stored_20433 = glam_release!(___active_20316_alt_20394_stored_20433, glam_args)
                        __G_L_20284_size_20434 = glam_release!(__G_L_20284_size_20434, glam_args)
                        if ___D_reached_20303_new_20329_use_dense_20429[]
                            ___D_reached_20303_new_20329_nnz_count_20415 = glam_release!(___D_reached_20303_new_20329_nnz_count_20415, glam_args)
                            __D_reached_20303_new_20329 = glam_release!(__D_reached_20303_new_20329, glam_args)
                            __D_reached_20303_new_20329 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_20316_alt_20394, 0), finch_size(_G_L_20284, 1), ))
                            ___D_reached_20303_new_20329_nnz_count_20415 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ____D_reached_20303_new_20329_nnz_count_20415_local_22863 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_nnz_count_20415, ) = kernel_536685a6d79f46bb9f50140935d57af8(__active_20316_alt_20394, _G_L_20284, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __G_L_20284_stored_20422, __G_L_20284_stored_20435, _G_H_20287, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, ____D_reached_20303_new_20329_nnz_count_20415_local_22863, finch_size(__active_20316_alt_20394, 0), finch_size(__active_20316_alt_20394, 1), finch_size(_G_L_20284, 1))
                            ____D_reached_20303_new_20329_nnz_count_20415_local_22863 = glam_release!(____D_reached_20303_new_20329_nnz_count_20415_local_22863, glam_args)
                            ___D_reached_20303_new_20329_use_dense_20429 = glam_release!(___D_reached_20303_new_20329_use_dense_20429, glam_args)
                            ___D_reached_20303_new_20329_stored_20437 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 0)
                            ___D_reached_20303_new_20329_stored_20438 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 1)
                            ___D_reached_20303_new_20329_size_20439 = glam_size(__D_reached_20303_new_20329, 0)
                            ___D_reached_20303_new_20329_size_20440 = glam_size(__D_reached_20303_new_20329, 1)
                            ___D_reached_20303_new_20329_use_dense_20429 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            ___D_reached_20303_new_20329_to_sparse_20441 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_to_sparse_20441, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_79bdd405808e4613ba4f2c33791ed5d2(___D_reached_20303_new_20329_stored_20437, ___D_reached_20303_new_20329_stored_20438, ___D_reached_20303_new_20329_size_20439, ___D_reached_20303_new_20329_size_20440, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_use_dense_20429, ___D_reached_20303_new_20329_to_sparse_20441)
                            ___D_reached_20303_new_20329_size_20439 = glam_release!(___D_reached_20303_new_20329_size_20439, glam_args)
                            ___D_reached_20303_new_20329_size_20440 = glam_release!(___D_reached_20303_new_20329_size_20440, glam_args)
                            ___D_reached_20303_new_20329_stored_20437 = glam_release!(___D_reached_20303_new_20329_stored_20437, glam_args)
                            ___D_reached_20303_new_20329_stored_20438 = glam_release!(___D_reached_20303_new_20329_stored_20438, glam_args)
                            if ___D_reached_20303_new_20329_to_sparse_20441[]
                                ___D_reached_20303_new_20329_to_sparse_20441 = glam_release!(___D_reached_20303_new_20329_to_sparse_20441, glam_args)
                                ___D_reached_20303_new_20329_alt_20411 = glam_release!(___D_reached_20303_new_20329_alt_20411, glam_args)
                                ___D_reached_20303_new_20329_alt_20411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1), ))
                                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_3ccf05150ed748e0a8c32917b14d2d8e(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_alt_20411, finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1))
                            else
                                ___D_reached_20303_new_20329_to_sparse_20441 = glam_release!(___D_reached_20303_new_20329_to_sparse_20441, glam_args)
                            end
                        else
                            ___D_reached_20303_new_20329_alt_20411 = glam_release!(___D_reached_20303_new_20329_alt_20411, glam_args)
                            ___D_reached_20303_new_20329_alt_20411 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_20316_alt_20394, 0), finch_size(_G_L_20284, 1), ))
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_cb9158a2f2ba4551a4dd32fc2a4fb91f(__active_20316_alt_20394, _G_L_20284, ___D_reached_20303_new_20329_use_dense_20429, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, _G_H_20287, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_alt_20411, finch_size(__active_20316_alt_20394, 0), finch_size(__active_20316_alt_20394, 1), finch_size(_G_L_20284, 1))
                        end
                        ___D_reached_20303_new_20329_in_dense_20414 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_51557f36c8544e24b7b967160c657291(___D_reached_20303_new_20329_use_dense_20429, ___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_in_dense_20414)
                        ___D_reached_20303_new_20329_use_dense_20429 = glam_release!(___D_reached_20303_new_20329_use_dense_20429, glam_args)
                    end
                    if ___D_reached_20303_new_20329_in_dense_20414[]
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_ab856e963ec84778a357489fcaad3c52(D, __D_reached_20303_new_20329, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, finch_size(D, 0), finch_size(D, 1))
                        __active_20316_size_20400 = glam_size(_active_20316, 0)
                        __active_20316_size_20401 = glam_size(_active_20316, 1)
                        ___D_reached_20303_new_20329_stored_20402 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 0)
                        ___D_reached_20303_new_20329_stored_20403 = glam_nnz(__D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, 1)
                        __active_20316_est_20404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_20316_use_dense_20399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_6fe0000700fb42e3b34cb4abd16c7ec9(___D_reached_20303_new_20329_stored_20402, ___D_reached_20303_new_20329_stored_20403, __active_20316_size_20400, __active_20316_size_20401, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_est_20404, __active_20316_use_dense_20399)
                        ___D_reached_20303_new_20329_stored_20402 = glam_release!(___D_reached_20303_new_20329_stored_20402, glam_args)
                        ___D_reached_20303_new_20329_stored_20403 = glam_release!(___D_reached_20303_new_20329_stored_20403, glam_args)
                        __active_20316_est_20404 = glam_release!(__active_20316_est_20404, glam_args)
                        __active_20316_size_20400 = glam_release!(__active_20316_size_20400, glam_args)
                        __active_20316_size_20401 = glam_release!(__active_20316_size_20401, glam_args)
                        if __active_20316_use_dense_20399[]
                            __active_20316_nnz_count_20398 = glam_release!(__active_20316_nnz_count_20398, glam_args)
                            _active_20316 = glam_release!(_active_20316, glam_args)
                            _active_20316 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1), ))
                            __active_20316_nnz_count_20398 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_20301_local_23339 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20302_local_23342 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_20316_nnz_count_20398_local_23345 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_nnz_count_20398, ) = kernel_84d022ca98844a47a30fcc5bf1a517ea(__D_reached_20303_new_20329, __D_bucket_20281_prev_20315, D, _lo_20301, _hi_20302, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _start_20280, _active_20316, __active_20316_nnz_count_20398, __lo_20301_local_23339, __hi_20302_local_23342, ___active_20316_nnz_count_20398_local_23345, finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1))
                            ___active_20316_nnz_count_20398_local_23345 = glam_release!(___active_20316_nnz_count_20398_local_23345, glam_args)
                            __active_20316_use_dense_20399 = glam_release!(__active_20316_use_dense_20399, glam_args)
                            __hi_20302_local_23342 = glam_release!(__hi_20302_local_23342, glam_args)
                            __lo_20301_local_23339 = glam_release!(__lo_20301_local_23339, glam_args)
                            __active_20316_stored_20405 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 0)
                            __active_20316_stored_20406 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 1)
                            __active_20316_size_20407 = glam_size(_active_20316, 0)
                            __active_20316_size_20408 = glam_size(_active_20316, 1)
                            __active_20316_use_dense_20399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_20316_to_sparse_20409 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_to_sparse_20409, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_3c6c3cf331654a08b4d6ce88aafbc753(__active_20316_stored_20405, __active_20316_stored_20406, __active_20316_size_20407, __active_20316_size_20408, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_use_dense_20399, __active_20316_to_sparse_20409)
                            __active_20316_size_20407 = glam_release!(__active_20316_size_20407, glam_args)
                            __active_20316_size_20408 = glam_release!(__active_20316_size_20408, glam_args)
                            __active_20316_stored_20405 = glam_release!(__active_20316_stored_20405, glam_args)
                            __active_20316_stored_20406 = glam_release!(__active_20316_stored_20406, glam_args)
                            if __active_20316_to_sparse_20409[]
                                __active_20316_to_sparse_20409 = glam_release!(__active_20316_to_sparse_20409, glam_args)
                                __active_20316_alt_20394 = glam_release!(__active_20316_alt_20394, glam_args)
                                __active_20316_alt_20394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20316, 0), finch_size(_active_20316, 1), ))
                                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_eca24096d4f347e8aef290be3e681a61(_active_20316, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_alt_20394, finch_size(_active_20316, 0), finch_size(_active_20316, 1))
                            else
                                __active_20316_to_sparse_20409 = glam_release!(__active_20316_to_sparse_20409, glam_args)
                            end
                        else
                            __active_20316_alt_20394 = glam_release!(__active_20316_alt_20394, glam_args)
                            __active_20316_alt_20394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1), ))
                            __lo_20301_local_23400 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20302_local_23403 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_dcc379dbd31547f1830ea1f5ddd471a6(__D_reached_20303_new_20329, __D_bucket_20281_prev_20315, D, _lo_20301, _hi_20302, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _start_20280, __active_20316_alt_20394, __lo_20301_local_23400, __hi_20302_local_23403, finch_size(__D_reached_20303_new_20329, 0), finch_size(__D_reached_20303_new_20329, 1))
                            __hi_20302_local_23403 = glam_release!(__hi_20302_local_23403, glam_args)
                            __lo_20301_local_23400 = glam_release!(__lo_20301_local_23400, glam_args)
                        end
                    else
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_b7eb3b09ee554edd8c4841e7ccd913a1(D, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, finch_size(D, 0), finch_size(D, 1))
                        __active_20316_size_20400 = glam_size(_active_20316, 0)
                        __active_20316_size_20401 = glam_size(_active_20316, 1)
                        ___D_reached_20303_new_20329_stored_20402 = glam_dimension_size(___D_reached_20303_new_20329_alt_20411, 0)
                        ___D_reached_20303_new_20329_stored_20403 = glam_dimension_size(___D_reached_20303_new_20329_alt_20411, 1)
                        __active_20316_est_20404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_20316_use_dense_20399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_6fe0000700fb42e3b34cb4abd16c7ec9(___D_reached_20303_new_20329_stored_20402, ___D_reached_20303_new_20329_stored_20403, __active_20316_size_20400, __active_20316_size_20401, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_est_20404, __active_20316_use_dense_20399)
                        ___D_reached_20303_new_20329_stored_20402 = glam_release!(___D_reached_20303_new_20329_stored_20402, glam_args)
                        ___D_reached_20303_new_20329_stored_20403 = glam_release!(___D_reached_20303_new_20329_stored_20403, glam_args)
                        __active_20316_est_20404 = glam_release!(__active_20316_est_20404, glam_args)
                        __active_20316_size_20400 = glam_release!(__active_20316_size_20400, glam_args)
                        __active_20316_size_20401 = glam_release!(__active_20316_size_20401, glam_args)
                        if __active_20316_use_dense_20399[]
                            __active_20316_nnz_count_20398 = glam_release!(__active_20316_nnz_count_20398, glam_args)
                            _active_20316 = glam_release!(_active_20316, glam_args)
                            _active_20316 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1), ))
                            __active_20316_nnz_count_20398 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __lo_20301_local_23630 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20302_local_23633 = Finch.Scalar{0.0, Float64}(0.0)
                            ___active_20316_nnz_count_20398_local_23636 = Finch.Scalar{0, Int64}(0)
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_nnz_count_20398, ) = kernel_08feeacff6404e32b75566d6793ec48b(___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, D, _lo_20301, _hi_20302, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _start_20280, _active_20316, __active_20316_nnz_count_20398, __lo_20301_local_23630, __hi_20302_local_23633, ___active_20316_nnz_count_20398_local_23636, finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1))
                            ___active_20316_nnz_count_20398_local_23636 = glam_release!(___active_20316_nnz_count_20398_local_23636, glam_args)
                            __active_20316_use_dense_20399 = glam_release!(__active_20316_use_dense_20399, glam_args)
                            __hi_20302_local_23633 = glam_release!(__hi_20302_local_23633, glam_args)
                            __lo_20301_local_23630 = glam_release!(__lo_20301_local_23630, glam_args)
                            __active_20316_stored_20405 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 0)
                            __active_20316_stored_20406 = glam_nnz(_active_20316, __active_20316_nnz_count_20398, 1)
                            __active_20316_size_20407 = glam_size(_active_20316, 0)
                            __active_20316_size_20408 = glam_size(_active_20316, 1)
                            __active_20316_use_dense_20399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_20316_to_sparse_20409 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_to_sparse_20409, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_3c6c3cf331654a08b4d6ce88aafbc753(__active_20316_stored_20405, __active_20316_stored_20406, __active_20316_size_20407, __active_20316_size_20408, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_use_dense_20399, __active_20316_to_sparse_20409)
                            __active_20316_size_20407 = glam_release!(__active_20316_size_20407, glam_args)
                            __active_20316_size_20408 = glam_release!(__active_20316_size_20408, glam_args)
                            __active_20316_stored_20405 = glam_release!(__active_20316_stored_20405, glam_args)
                            __active_20316_stored_20406 = glam_release!(__active_20316_stored_20406, glam_args)
                            if __active_20316_to_sparse_20409[]
                                __active_20316_to_sparse_20409 = glam_release!(__active_20316_to_sparse_20409, glam_args)
                                __active_20316_alt_20394 = glam_release!(__active_20316_alt_20394, glam_args)
                                __active_20316_alt_20394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20316, 0), finch_size(_active_20316, 1), ))
                                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_eca24096d4f347e8aef290be3e681a61(_active_20316, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_alt_20394, finch_size(_active_20316, 0), finch_size(_active_20316, 1))
                            else
                                __active_20316_to_sparse_20409 = glam_release!(__active_20316_to_sparse_20409, glam_args)
                            end
                        else
                            __active_20316_alt_20394 = glam_release!(__active_20316_alt_20394, glam_args)
                            __active_20316_alt_20394 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1), ))
                            __lo_20301_local_23691 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_20302_local_23694 = Finch.Scalar{0.0, Float64}(0.0)
                            (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_c04e2b86617a479592e98adb13f37926(___D_reached_20303_new_20329_alt_20411, __D_bucket_20281_prev_20315, D, _lo_20301, _hi_20302, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _start_20280, __active_20316_alt_20394, __lo_20301_local_23691, __hi_20302_local_23694, finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1))
                            __hi_20302_local_23694 = glam_release!(__hi_20302_local_23694, glam_args)
                            __lo_20301_local_23691 = glam_release!(__lo_20301_local_23691, glam_args)
                        end
                    end
                    __active_20316_in_dense_20397 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_dense_20397, __active_20316_use_dense_20399, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_02a62bd6d5a74598aae545e3c18af6d4(__active_20316_use_dense_20399, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_in_dense_20397)
                    if __active_20316_use_dense_20399[]
                        __active_20316_use_dense_20399 = glam_release!(__active_20316_use_dense_20399, glam_args)
                        _changed_20330 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_20301_local_23865 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_20302_local_23868 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_20330_local_23871 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_dense_20397, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _changed_20330, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_c197b96cab4f4320b0880d1356acceda(_active_20316, D, _lo_20301, _hi_20302, __D_bucket_20281_prev_20315, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_dense_20397, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _start_20280, _changed_20330, __lo_20301_local_23865, __hi_20302_local_23868, __changed_20330_local_23871, finch_size(_active_20316, 0), finch_size(_active_20316, 1))
                        __changed_20330_local_23871 = glam_release!(__changed_20330_local_23871, glam_args)
                        __hi_20302_local_23868 = glam_release!(__hi_20302_local_23868, glam_args)
                        __lo_20301_local_23865 = glam_release!(__lo_20301_local_23865, glam_args)
                    else
                        __active_20316_use_dense_20399 = glam_release!(__active_20316_use_dense_20399, glam_args)
                        _changed_20330 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_20301_local_23930 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_20302_local_23933 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_20330_local_23936 = Finch.Scalar{false, Bool}(false)
                        (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_bucket_20281_prev_20315, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_dense_20397, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _changed_20330, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_679d39d37497411f9133fd9ab7514ca9(__active_20316_alt_20394, D, _lo_20301, _hi_20302, __D_bucket_20281_prev_20315, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_in_dense_20397, _G_H_20287, _G_L_20284, _active_20316, _bucket_20299, _delta_20279, _start_20280, _changed_20330, __lo_20301_local_23930, __hi_20302_local_23933, __changed_20330_local_23936, finch_size(__active_20316_alt_20394, 0), finch_size(__active_20316_alt_20394, 1))
                        __changed_20330_local_23936 = glam_release!(__changed_20330_local_23936, glam_args)
                        __hi_20302_local_23933 = glam_release!(__hi_20302_local_23933, glam_args)
                        __lo_20301_local_23930 = glam_release!(__lo_20301_local_23930, glam_args)
                    end
                end
                _changed_20330 = glam_release!(_changed_20330, glam_args)
                __active_20316_in_alt_20410 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, __active_20316_in_alt_20410, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_48418a4af6ea40afbc502854567ab10e(__active_20316_in_dense_20397, ___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_dense_20414, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __active_20316_in_alt_20410)
                __D_bucket_20281_prev_20315 = glam_release!(__D_bucket_20281_prev_20315, glam_args)
                __active_20316_in_dense_20397 = glam_release!(__active_20316_in_dense_20397, glam_args)
                __active_20316_nnz_count_20398 = glam_release!(__active_20316_nnz_count_20398, glam_args)
                _active_20316 = glam_release!(_active_20316, glam_args)
                if __active_20316_in_alt_20410[]
                    __active_20316_in_alt_20410 = glam_release!(__active_20316_in_alt_20410, glam_args)
                else
                    __active_20316_in_alt_20410 = glam_release!(__active_20316_in_alt_20410, glam_args)
                end
                ___D_reached_20303_new_20329_in_alt_20442 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (___D_reached_20303_new_20329_alt_20411, ___D_reached_20303_new_20329_in_alt_20442, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ) = kernel_84fcf2a80469405595f6bb6b05ca72a3(___D_reached_20303_new_20329_in_dense_20414, ___D_reached_20303_new_20329_alt_20411, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_in_alt_20442)
                ___D_reached_20303_new_20329_in_dense_20414 = glam_release!(___D_reached_20303_new_20329_in_dense_20414, glam_args)
                if ___D_reached_20303_new_20329_in_alt_20442[]
                    ___D_reached_20303_new_20329_in_alt_20442 = glam_release!(___D_reached_20303_new_20329_in_alt_20442, glam_args)
                    ___D_reached_20303_new_20329_nnz_count_20415 = glam_release!(___D_reached_20303_new_20329_nnz_count_20415, glam_args)
                    __D_reached_20303_new_20329 = glam_release!(__D_reached_20303_new_20329, glam_args)
                    __D_reached_20303_new_20329 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1), ))
                    ___D_reached_20303_new_20329_nnz_count_20415 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ____D_reached_20303_new_20329_nnz_count_20415_local_24023 = Finch.Scalar{0, Int64}(0)
                    (___D_reached_20303_new_20329_alt_20411, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, ___D_reached_20303_new_20329_nnz_count_20415, ) = kernel_e929c3fd07c242d89a0eb0d32ec34c2a(___D_reached_20303_new_20329_alt_20411, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _delta_20279, _hi_20302, _lo_20301, _start_20280, D, __D_reached_20303_new_20329, ___D_reached_20303_new_20329_nnz_count_20415, ____D_reached_20303_new_20329_nnz_count_20415_local_24023, finch_size(___D_reached_20303_new_20329_alt_20411, 0), finch_size(___D_reached_20303_new_20329_alt_20411, 1))
                    ____D_reached_20303_new_20329_nnz_count_20415_local_24023 = glam_release!(____D_reached_20303_new_20329_nnz_count_20415_local_24023, glam_args)
                else
                    ___D_reached_20303_new_20329_in_alt_20442 = glam_release!(___D_reached_20303_new_20329_in_alt_20442, glam_args)
                end
                _D_bucket_20281 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_20306 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_20300 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_20309 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __lo_20301_local_24085 = Finch.Scalar{0.0, Float64}(0.0)
                __hi_20302_local_24088 = Finch.Scalar{0.0, Float64}(0.0)
                __bucket_20299_local_24091 = Finch.Scalar{0, Int64}(0)
                __start_20280_local_24094 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_20279_local_24097 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_20300_local_24100 = Finch.Scalar{0, Int64}(0)
                (___D_reached_20303_new_20329_alt_20411, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_H_20287, _G_L_20284, _bucket_20299, _condition_20309, _delta_20279, _start_20280, D, ) = kernel_7056748bc59c4664bd9c19f1ff1304bb(D, _lo_20301, _hi_20302, _G_H_20287, _bucket_20299, _start_20280, _delta_20279, ___D_reached_20303_new_20329_alt_20411, __D_reached_20303_new_20329, __G_L_20284_stored_20422, __G_L_20284_stored_20435, __active_20316_alt_20394, _G_L_20284, _D_bucket_20281, _D_reached_heavy_20306, _remaining_20300, _condition_20309, __lo_20301_local_24085, __hi_20302_local_24088, __bucket_20299_local_24091, __start_20280_local_24094, __delta_20279_local_24097, __remaining_20300_local_24100, finch_size(D, 0), finch_size(D, 1))
                __bucket_20299_local_24091 = glam_release!(__bucket_20299_local_24091, glam_args)
                __delta_20279_local_24097 = glam_release!(__delta_20279_local_24097, glam_args)
                __hi_20302_local_24088 = glam_release!(__hi_20302_local_24088, glam_args)
                __lo_20301_local_24085 = glam_release!(__lo_20301_local_24085, glam_args)
                __remaining_20300_local_24100 = glam_release!(__remaining_20300_local_24100, glam_args)
                __start_20280_local_24094 = glam_release!(__start_20280_local_24094, glam_args)
                _D_bucket_20281 = glam_release!(_D_bucket_20281, glam_args)
                _D_reached_heavy_20306 = glam_release!(_D_reached_heavy_20306, glam_args)
                _hi_20302 = glam_release!(_hi_20302, glam_args)
                _lo_20301 = glam_release!(_lo_20301, glam_args)
                _remaining_20300 = glam_release!(_remaining_20300, glam_args)
            end
            _condition_20309 = glam_release!(_condition_20309, glam_args)
            ___D_reached_20303_new_20329_alt_20411 = glam_release!(___D_reached_20303_new_20329_alt_20411, glam_args)
            ___D_reached_20303_new_20329_nnz_count_20415 = glam_release!(___D_reached_20303_new_20329_nnz_count_20415, glam_args)
            __D_reached_20303_new_20329 = glam_release!(__D_reached_20303_new_20329, glam_args)
            __G_L_20284_stored_20422 = glam_release!(__G_L_20284_stored_20422, glam_args)
            __G_L_20284_stored_20435 = glam_release!(__G_L_20284_stored_20435, glam_args)
            __active_20316_alt_20394 = glam_release!(__active_20316_alt_20394, glam_args)
            _G_H_20287 = glam_release!(_G_H_20287, glam_args)
            _G_L_20284 = glam_release!(_G_L_20284, glam_args)
            _bucket_20299 = glam_release!(_bucket_20299, glam_args)
            _delta_20279 = glam_release!(_delta_20279, glam_args)
            _start_20280 = glam_release!(_start_20280, glam_args)
        end
    else
        _condition_20312 = glam_release!(_condition_20312, glam_args)
        _active_20320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_20319 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
        __active_20320_nnz_count_20447 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        ___active_20320_nnz_count_20447_local_20564 = Finch.Scalar{0, Int64}(0)
        (_D_prev_20319, _active_20320, D, D_new, G, __active_20320_nnz_count_20447, ) = kernel_7f86251b5bad495883accce6a9a3577d(D, D_new, G, _active_20320, _D_prev_20319, __active_20320_nnz_count_20447, ___active_20320_nnz_count_20447_local_20564, finch_size(D, 0), finch_size(D, 1))
        ___active_20320_nnz_count_20447_local_20564 = glam_release!(___active_20320_nnz_count_20447_local_20564, glam_args)
        _init_arg_20343 = glam_size(D_new, 0)
        _init_arg_20344 = glam_size(D_new, 1)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_20337 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20343[]) * Int(_init_arg_20344[]))), Int(_init_arg_20344[])), Int(_init_arg_20343[])))
        _init_arg_20343 = glam_release!(_init_arg_20343, glam_args)
        _init_arg_20344 = glam_release!(_init_arg_20344, glam_args)
        __D_new_new_20337_nnz_count_20466 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_20338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_D_new_new_20337, _D_prev_20319, _active_20320, _changed_20338, D, G, ) = kernel_1726914e18054810940fd87102bdcfcb(_D_new_new_20337, _D_prev_20319, _active_20320, D, G, _changed_20338)
        _init_arg_20444 = glam_size(_active_20320, 0)
        _init_arg_20445 = glam_size(_active_20320, 1)
        __active_20320_alt_20443 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20444[]) * Int(_init_arg_20445[]))), Int(_init_arg_20445[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20444[]) + 1)), zeros(Bool, Int(_init_arg_20444[]) * Int(_init_arg_20445[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20444[])))
        _init_arg_20444 = glam_release!(_init_arg_20444, glam_args)
        _init_arg_20445 = glam_release!(_init_arg_20445, glam_args)
        __active_20320_in_dense_20446 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _D_prev_20319, _active_20320, _changed_20338, D, G, ) = kernel_d6a3d3f633cd48338c4bf4baed9b4dfd(__active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _active_20320, _changed_20338, D, G, __active_20320_in_dense_20446)
        _init_arg_20463 = glam_size(_D_new_new_20337, 0)
        _init_arg_20464 = glam_size(_D_new_new_20337, 1)
        __D_new_new_20337_alt_20462 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_20463[]) * Int(_init_arg_20464[]))), Int(_init_arg_20464[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_20463[]) + 1)), zeros(Bool, Int(_init_arg_20463[]) * Int(_init_arg_20464[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_20463[])))
        _init_arg_20463 = glam_release!(_init_arg_20463, glam_args)
        _init_arg_20464 = glam_release!(_init_arg_20464, glam_args)
        __D_new_new_20337_in_dense_20465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _D_prev_20319, _active_20320, _changed_20338, D, G, ) = kernel_3376ea82b4ec46b0ad9ec418b6227d92(__D_new_new_20337_alt_20462, __active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _D_prev_20319, _active_20320, _changed_20338, D, G, __D_new_new_20337_in_dense_20465)
        _G_stored_20473 = glam_dimension_size(G, 1)
        _G_stored_20486 = glam_dimension_size(G, 1)
        while _changed_20338[]
            _changed_20338 = glam_release!(_changed_20338, glam_args)
            __D_new_new_20337_in_dense_20465 = glam_release!(__D_new_new_20337_in_dense_20465, glam_args)
            if __active_20320_in_dense_20446[]
                __active_20320_in_dense_20446 = glam_release!(__active_20320_in_dense_20446, glam_args)
                __D_new_new_20337_size_20468 = glam_size(_D_new_new_20337, 0)
                __D_new_new_20337_size_20469 = glam_size(_D_new_new_20337, 1)
                __active_20320_stored_20470 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 0)
                __active_20320_stored_20471 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 1)
                _G_size_20472 = glam_size(G, 0)
                __D_new_new_20337_est_20474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_20337_use_dense_20467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_49bbc1ab92724559a7203bb663af5bca(__active_20320_stored_20470, __active_20320_stored_20471, _G_size_20472, _G_stored_20473, __D_new_new_20337_size_20468, __D_new_new_20337_size_20469, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_est_20474, __D_new_new_20337_use_dense_20467)
                __D_new_new_20337_est_20474 = glam_release!(__D_new_new_20337_est_20474, glam_args)
                __D_new_new_20337_size_20468 = glam_release!(__D_new_new_20337_size_20468, glam_args)
                __D_new_new_20337_size_20469 = glam_release!(__D_new_new_20337_size_20469, glam_args)
                __active_20320_stored_20470 = glam_release!(__active_20320_stored_20470, glam_args)
                __active_20320_stored_20471 = glam_release!(__active_20320_stored_20471, glam_args)
                _G_size_20472 = glam_release!(_G_size_20472, glam_args)
                if __D_new_new_20337_use_dense_20467[]
                    __D_new_new_20337_nnz_count_20466 = glam_release!(__D_new_new_20337_nnz_count_20466, glam_args)
                    _D_new_new_20337 = glam_release!(_D_new_new_20337, glam_args)
                    _D_new_new_20337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_20320, 0), finch_size(G, 1), ))
                    __D_new_new_20337_nnz_count_20466 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___D_new_new_20337_nnz_count_20466_local_24282 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_nnz_count_20466, ) = kernel_a0f29a0272fb4be18b73d639686dc7b3(_active_20320, G, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_prev_20319, _G_stored_20473, _G_stored_20486, D, _D_new_new_20337, __D_new_new_20337_nnz_count_20466, ___D_new_new_20337_nnz_count_20466_local_24282, finch_size(_active_20320, 0), finch_size(_active_20320, 1), finch_size(G, 1))
                    ___D_new_new_20337_nnz_count_20466_local_24282 = glam_release!(___D_new_new_20337_nnz_count_20466_local_24282, glam_args)
                    __D_new_new_20337_use_dense_20467 = glam_release!(__D_new_new_20337_use_dense_20467, glam_args)
                    __D_new_new_20337_stored_20475 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 0)
                    __D_new_new_20337_stored_20476 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 1)
                    __D_new_new_20337_size_20477 = glam_size(_D_new_new_20337, 0)
                    __D_new_new_20337_size_20478 = glam_size(_D_new_new_20337, 1)
                    __D_new_new_20337_use_dense_20467 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_20337_to_sparse_20479 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_to_sparse_20479, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_90b894011e714d4582ee93a56fb71e0b(__D_new_new_20337_stored_20475, __D_new_new_20337_stored_20476, __D_new_new_20337_size_20477, __D_new_new_20337_size_20478, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_use_dense_20467, __D_new_new_20337_to_sparse_20479)
                    __D_new_new_20337_size_20477 = glam_release!(__D_new_new_20337_size_20477, glam_args)
                    __D_new_new_20337_size_20478 = glam_release!(__D_new_new_20337_size_20478, glam_args)
                    __D_new_new_20337_stored_20475 = glam_release!(__D_new_new_20337_stored_20475, glam_args)
                    __D_new_new_20337_stored_20476 = glam_release!(__D_new_new_20337_stored_20476, glam_args)
                    if __D_new_new_20337_to_sparse_20479[]
                        __D_new_new_20337_to_sparse_20479 = glam_release!(__D_new_new_20337_to_sparse_20479, glam_args)
                        __D_new_new_20337_alt_20462 = glam_release!(__D_new_new_20337_alt_20462, glam_args)
                        __D_new_new_20337_alt_20462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1), ))
                        (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_70746842032a444dbb2651aded87f2aa(_D_new_new_20337, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_alt_20462, finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1))
                    else
                        __D_new_new_20337_to_sparse_20479 = glam_release!(__D_new_new_20337_to_sparse_20479, glam_args)
                    end
                else
                    __D_new_new_20337_alt_20462 = glam_release!(__D_new_new_20337_alt_20462, glam_args)
                    __D_new_new_20337_alt_20462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20320, 0), finch_size(G, 1), ))
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_26aec1865a1a4d17ac9995424f9059f8(_active_20320, G, __D_new_new_20337_use_dense_20467, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, D, __D_new_new_20337_alt_20462, finch_size(_active_20320, 0), finch_size(_active_20320, 1), finch_size(G, 1))
                end
                __D_new_new_20337_in_dense_20465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_373f88eade454b29930bd3c02f835c33(__D_new_new_20337_use_dense_20467, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_in_dense_20465)
                __D_new_new_20337_use_dense_20467 = glam_release!(__D_new_new_20337_use_dense_20467, glam_args)
            else
                __active_20320_in_dense_20446 = glam_release!(__active_20320_in_dense_20446, glam_args)
                __D_new_new_20337_size_20481 = glam_size(_D_new_new_20337, 0)
                __D_new_new_20337_size_20482 = glam_size(_D_new_new_20337, 1)
                ___active_20320_alt_20443_size_20483 = glam_size(__active_20320_alt_20443, 0)
                ___active_20320_alt_20443_stored_20484 = glam_dimension_size(__active_20320_alt_20443, 1)
                _G_size_20485 = glam_size(G, 0)
                __D_new_new_20337_est_20487 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __D_new_new_20337_use_dense_20480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20480, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_acdfd6ff4257447b8129ec457c95d27e(___active_20320_alt_20443_size_20483, ___active_20320_alt_20443_stored_20484, _G_size_20485, _G_stored_20486, __D_new_new_20337_size_20481, __D_new_new_20337_size_20482, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _active_20320, D, G, __D_new_new_20337_est_20487, __D_new_new_20337_use_dense_20480)
                ___active_20320_alt_20443_size_20483 = glam_release!(___active_20320_alt_20443_size_20483, glam_args)
                ___active_20320_alt_20443_stored_20484 = glam_release!(___active_20320_alt_20443_stored_20484, glam_args)
                __D_new_new_20337_est_20487 = glam_release!(__D_new_new_20337_est_20487, glam_args)
                __D_new_new_20337_size_20481 = glam_release!(__D_new_new_20337_size_20481, glam_args)
                __D_new_new_20337_size_20482 = glam_release!(__D_new_new_20337_size_20482, glam_args)
                _G_size_20485 = glam_release!(_G_size_20485, glam_args)
                if __D_new_new_20337_use_dense_20480[]
                    __D_new_new_20337_nnz_count_20466 = glam_release!(__D_new_new_20337_nnz_count_20466, glam_args)
                    _D_new_new_20337 = glam_release!(_D_new_new_20337, glam_args)
                    _D_new_new_20337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_20320_alt_20443, 0), finch_size(G, 1), ))
                    __D_new_new_20337_nnz_count_20466 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___D_new_new_20337_nnz_count_20466_local_24523 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_nnz_count_20466, ) = kernel_6bd142622373477f9ae10a69d1c9f9d7(__active_20320_alt_20443, G, __D_new_new_20337_alt_20462, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, _D_new_new_20337, __D_new_new_20337_nnz_count_20466, ___D_new_new_20337_nnz_count_20466_local_24523, finch_size(__active_20320_alt_20443, 0), finch_size(__active_20320_alt_20443, 1), finch_size(G, 1))
                    ___D_new_new_20337_nnz_count_20466_local_24523 = glam_release!(___D_new_new_20337_nnz_count_20466_local_24523, glam_args)
                    __D_new_new_20337_use_dense_20480 = glam_release!(__D_new_new_20337_use_dense_20480, glam_args)
                    __D_new_new_20337_stored_20488 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 0)
                    __D_new_new_20337_stored_20489 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 1)
                    __D_new_new_20337_size_20490 = glam_size(_D_new_new_20337, 0)
                    __D_new_new_20337_size_20491 = glam_size(_D_new_new_20337, 1)
                    __D_new_new_20337_use_dense_20480 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_new_new_20337_to_sparse_20492 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_to_sparse_20492, __D_new_new_20337_use_dense_20480, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_90b894011e714d4582ee93a56fb71e0b(__D_new_new_20337_stored_20488, __D_new_new_20337_stored_20489, __D_new_new_20337_size_20490, __D_new_new_20337_size_20491, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_use_dense_20480, __D_new_new_20337_to_sparse_20492)
                    __D_new_new_20337_size_20490 = glam_release!(__D_new_new_20337_size_20490, glam_args)
                    __D_new_new_20337_size_20491 = glam_release!(__D_new_new_20337_size_20491, glam_args)
                    __D_new_new_20337_stored_20488 = glam_release!(__D_new_new_20337_stored_20488, glam_args)
                    __D_new_new_20337_stored_20489 = glam_release!(__D_new_new_20337_stored_20489, glam_args)
                    if __D_new_new_20337_to_sparse_20492[]
                        __D_new_new_20337_to_sparse_20492 = glam_release!(__D_new_new_20337_to_sparse_20492, glam_args)
                        __D_new_new_20337_alt_20462 = glam_release!(__D_new_new_20337_alt_20462, glam_args)
                        __D_new_new_20337_alt_20462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1), ))
                        (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20480, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_70746842032a444dbb2651aded87f2aa(_D_new_new_20337, __D_new_new_20337_use_dense_20480, __active_20320_alt_20443, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_alt_20462, finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1))
                    else
                        __D_new_new_20337_to_sparse_20492 = glam_release!(__D_new_new_20337_to_sparse_20492, glam_args)
                    end
                else
                    __D_new_new_20337_alt_20462 = glam_release!(__D_new_new_20337_alt_20462, glam_args)
                    __D_new_new_20337_alt_20462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_20320_alt_20443, 0), finch_size(G, 1), ))
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_use_dense_20480, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_f1c634ccb39541b2a4ae24c84470ee6e(__active_20320_alt_20443, G, __D_new_new_20337_use_dense_20480, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, __D_new_new_20337_alt_20462, finch_size(__active_20320_alt_20443, 0), finch_size(__active_20320_alt_20443, 1), finch_size(G, 1))
                end
                __D_new_new_20337_in_dense_20465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_373f88eade454b29930bd3c02f835c33(__D_new_new_20337_use_dense_20480, __D_new_new_20337_alt_20462, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __D_new_new_20337_in_dense_20465)
                __D_new_new_20337_use_dense_20480 = glam_release!(__D_new_new_20337_use_dense_20480, glam_args)
            end
            if __D_new_new_20337_in_dense_20465[]
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_8e89c988164b4dc1b65023d00140811a(D, _D_new_new_20337, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, G, finch_size(D, 0), finch_size(D, 1))
                __active_20320_size_20449 = glam_size(_active_20320, 0)
                __active_20320_size_20450 = glam_size(_active_20320, 1)
                _D_stored_20451 = glam_dimension_size(D, 0)
                _D_stored_20452 = glam_dimension_size(D, 1)
                __D_new_new_20337_stored_20453 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 0)
                __D_new_new_20337_stored_20454 = glam_nnz(_D_new_new_20337, __D_new_new_20337_nnz_count_20466, 1)
                __active_20320_est_20455 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_20320_use_dense_20448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_da81b71a357340898e355e723c073451(_D_stored_20451, _D_stored_20452, __D_new_new_20337_stored_20453, __D_new_new_20337_stored_20454, __active_20320_size_20449, __active_20320_size_20450, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_est_20455, __active_20320_use_dense_20448)
                __D_new_new_20337_stored_20453 = glam_release!(__D_new_new_20337_stored_20453, glam_args)
                __D_new_new_20337_stored_20454 = glam_release!(__D_new_new_20337_stored_20454, glam_args)
                __active_20320_est_20455 = glam_release!(__active_20320_est_20455, glam_args)
                __active_20320_size_20449 = glam_release!(__active_20320_size_20449, glam_args)
                __active_20320_size_20450 = glam_release!(__active_20320_size_20450, glam_args)
                _D_stored_20451 = glam_release!(_D_stored_20451, glam_args)
                _D_stored_20452 = glam_release!(_D_stored_20452, glam_args)
                if __active_20320_use_dense_20448[]
                    __active_20320_nnz_count_20447 = glam_release!(__active_20320_nnz_count_20447, glam_args)
                    _active_20320 = glam_release!(_active_20320, glam_args)
                    _active_20320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1), ))
                    __active_20320_nnz_count_20447 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_20320_nnz_count_20447_local_24877 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_nnz_count_20447, ) = kernel_7f2d5ea5c64c4af18bf65a6cc98fe74e(_D_new_new_20337, _D_prev_20319, D, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _G_stored_20473, _G_stored_20486, G, _active_20320, __active_20320_nnz_count_20447, ___active_20320_nnz_count_20447_local_24877, finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1))
                    ___active_20320_nnz_count_20447_local_24877 = glam_release!(___active_20320_nnz_count_20447_local_24877, glam_args)
                    __active_20320_use_dense_20448 = glam_release!(__active_20320_use_dense_20448, glam_args)
                    __active_20320_stored_20456 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 0)
                    __active_20320_stored_20457 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 1)
                    __active_20320_size_20458 = glam_size(_active_20320, 0)
                    __active_20320_size_20459 = glam_size(_active_20320, 1)
                    __active_20320_use_dense_20448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_20320_to_sparse_20460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_to_sparse_20460, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_73826ff116e34b95b0d5d4f53c94d529(__active_20320_stored_20456, __active_20320_stored_20457, __active_20320_size_20458, __active_20320_size_20459, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_use_dense_20448, __active_20320_to_sparse_20460)
                    __active_20320_size_20458 = glam_release!(__active_20320_size_20458, glam_args)
                    __active_20320_size_20459 = glam_release!(__active_20320_size_20459, glam_args)
                    __active_20320_stored_20456 = glam_release!(__active_20320_stored_20456, glam_args)
                    __active_20320_stored_20457 = glam_release!(__active_20320_stored_20457, glam_args)
                    if __active_20320_to_sparse_20460[]
                        __active_20320_to_sparse_20460 = glam_release!(__active_20320_to_sparse_20460, glam_args)
                        __active_20320_alt_20443 = glam_release!(__active_20320_alt_20443, glam_args)
                        __active_20320_alt_20443 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20320, 0), finch_size(_active_20320, 1), ))
                        (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_46ce73a087744d04a48d6add4a5fb93b(_active_20320, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, D, G, __active_20320_alt_20443, finch_size(_active_20320, 0), finch_size(_active_20320, 1))
                    else
                        __active_20320_to_sparse_20460 = glam_release!(__active_20320_to_sparse_20460, glam_args)
                    end
                else
                    __active_20320_alt_20443 = glam_release!(__active_20320_alt_20443, glam_args)
                    __active_20320_alt_20443 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1), ))
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_7aa9d843279b4531a0f0498a921e051a(_D_new_new_20337, _D_prev_20319, D, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_use_dense_20448, _G_stored_20473, _G_stored_20486, _active_20320, G, __active_20320_alt_20443, finch_size(_D_new_new_20337, 0), finch_size(_D_new_new_20337, 1))
                end
            else
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_27c9e1f9a3204a2fa8d7499963540e18(D, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, G, finch_size(D, 0), finch_size(D, 1))
                __active_20320_size_20449 = glam_size(_active_20320, 0)
                __active_20320_size_20450 = glam_size(_active_20320, 1)
                _D_stored_20451 = glam_dimension_size(D, 0)
                _D_stored_20452 = glam_dimension_size(D, 1)
                __D_new_new_20337_stored_20453 = glam_dimension_size(__D_new_new_20337_alt_20462, 0)
                __D_new_new_20337_stored_20454 = glam_dimension_size(__D_new_new_20337_alt_20462, 1)
                __active_20320_est_20455 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_20320_use_dense_20448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_da81b71a357340898e355e723c073451(_D_stored_20451, _D_stored_20452, __D_new_new_20337_stored_20453, __D_new_new_20337_stored_20454, __active_20320_size_20449, __active_20320_size_20450, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_est_20455, __active_20320_use_dense_20448)
                __D_new_new_20337_stored_20453 = glam_release!(__D_new_new_20337_stored_20453, glam_args)
                __D_new_new_20337_stored_20454 = glam_release!(__D_new_new_20337_stored_20454, glam_args)
                __active_20320_est_20455 = glam_release!(__active_20320_est_20455, glam_args)
                __active_20320_size_20449 = glam_release!(__active_20320_size_20449, glam_args)
                __active_20320_size_20450 = glam_release!(__active_20320_size_20450, glam_args)
                _D_stored_20451 = glam_release!(_D_stored_20451, glam_args)
                _D_stored_20452 = glam_release!(_D_stored_20452, glam_args)
                if __active_20320_use_dense_20448[]
                    __active_20320_nnz_count_20447 = glam_release!(__active_20320_nnz_count_20447, glam_args)
                    _active_20320 = glam_release!(_active_20320, glam_args)
                    _active_20320 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_new_new_20337_alt_20462, 0), finch_size(__D_new_new_20337_alt_20462, 1), ))
                    __active_20320_nnz_count_20447 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_20320_nnz_count_20447_local_25090 = Finch.Scalar{0, Int64}(0)
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_nnz_count_20447, ) = kernel_fc6c732d582e433b8625155b1bfadde4(__D_new_new_20337_alt_20462, _D_prev_20319, D, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _G_stored_20473, _G_stored_20486, G, _active_20320, __active_20320_nnz_count_20447, ___active_20320_nnz_count_20447_local_25090, finch_size(__D_new_new_20337_alt_20462, 0), finch_size(__D_new_new_20337_alt_20462, 1))
                    ___active_20320_nnz_count_20447_local_25090 = glam_release!(___active_20320_nnz_count_20447_local_25090, glam_args)
                    __active_20320_use_dense_20448 = glam_release!(__active_20320_use_dense_20448, glam_args)
                    __active_20320_stored_20456 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 0)
                    __active_20320_stored_20457 = glam_nnz(_active_20320, __active_20320_nnz_count_20447, 1)
                    __active_20320_size_20458 = glam_size(_active_20320, 0)
                    __active_20320_size_20459 = glam_size(_active_20320, 1)
                    __active_20320_use_dense_20448 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_20320_to_sparse_20460 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_to_sparse_20460, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_73826ff116e34b95b0d5d4f53c94d529(__active_20320_stored_20456, __active_20320_stored_20457, __active_20320_size_20458, __active_20320_size_20459, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_use_dense_20448, __active_20320_to_sparse_20460)
                    __active_20320_size_20458 = glam_release!(__active_20320_size_20458, glam_args)
                    __active_20320_size_20459 = glam_release!(__active_20320_size_20459, glam_args)
                    __active_20320_stored_20456 = glam_release!(__active_20320_stored_20456, glam_args)
                    __active_20320_stored_20457 = glam_release!(__active_20320_stored_20457, glam_args)
                    if __active_20320_to_sparse_20460[]
                        __active_20320_to_sparse_20460 = glam_release!(__active_20320_to_sparse_20460, glam_args)
                        __active_20320_alt_20443 = glam_release!(__active_20320_alt_20443, glam_args)
                        __active_20320_alt_20443 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_20320, 0), finch_size(_active_20320, 1), ))
                        (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_46ce73a087744d04a48d6add4a5fb93b(_active_20320, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, D, G, __active_20320_alt_20443, finch_size(_active_20320, 0), finch_size(_active_20320, 1))
                    else
                        __active_20320_to_sparse_20460 = glam_release!(__active_20320_to_sparse_20460, glam_args)
                    end
                else
                    __active_20320_alt_20443 = glam_release!(__active_20320_alt_20443, glam_args)
                    __active_20320_alt_20443 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_20337_alt_20462, 0), finch_size(__D_new_new_20337_alt_20462, 1), ))
                    (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_8190e0888b1d4db189a6c3782eecbce6(__D_new_new_20337_alt_20462, _D_prev_20319, D, __D_new_new_20337_in_dense_20465, __active_20320_use_dense_20448, _D_new_new_20337, _G_stored_20473, _G_stored_20486, _active_20320, G, __active_20320_alt_20443, finch_size(__D_new_new_20337_alt_20462, 0), finch_size(__D_new_new_20337_alt_20462, 1))
                end
            end
            __active_20320_in_dense_20446 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_in_dense_20446, __active_20320_use_dense_20448, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, ) = kernel_d28139a06c1b4ee59d444df0c8aadd9b(__active_20320_use_dense_20448, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, D, G, __active_20320_in_dense_20446)
            if __active_20320_use_dense_20448[]
                __active_20320_use_dense_20448 = glam_release!(__active_20320_use_dense_20448, glam_args)
                _changed_20338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_20338_local_25257 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, _changed_20338, D, G, ) = kernel_c068ac7264af47e1b727a0ed188f41f8(_active_20320, D, _D_prev_20319, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _G_stored_20473, _G_stored_20486, G, _changed_20338, __changed_20338_local_25257, finch_size(_active_20320, 0), finch_size(_active_20320, 1))
                __changed_20338_local_25257 = glam_release!(__changed_20338_local_25257, glam_args)
            else
                __active_20320_use_dense_20448 = glam_release!(__active_20320_use_dense_20448, glam_args)
                _changed_20338 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_20338_local_25302 = Finch.Scalar{false, Bool}(false)
                (__D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_alt_20443, __active_20320_in_dense_20446, _D_new_new_20337, _D_prev_20319, _G_stored_20473, _G_stored_20486, _active_20320, _changed_20338, D, G, ) = kernel_364e5bfa0f09459ab7be8fc609937ca7(__active_20320_alt_20443, D, _D_prev_20319, __D_new_new_20337_alt_20462, __D_new_new_20337_in_dense_20465, __active_20320_in_dense_20446, _D_new_new_20337, _G_stored_20473, _G_stored_20486, _active_20320, G, _changed_20338, __changed_20338_local_25302, finch_size(__active_20320_alt_20443, 0), finch_size(__active_20320_alt_20443, 1))
                __changed_20338_local_25302 = glam_release!(__changed_20338_local_25302, glam_args)
            end
        end
        _changed_20338 = glam_release!(_changed_20338, glam_args)
        __active_20320_in_alt_20461 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_20337_in_dense_20465, __active_20320_in_alt_20461, D, ) = kernel_9947722e53b14f9095819cd07aa24782(__active_20320_in_dense_20446, __D_new_new_20337_in_dense_20465, D, __active_20320_in_alt_20461)
        __D_new_new_20337_alt_20462 = glam_release!(__D_new_new_20337_alt_20462, glam_args)
        __D_new_new_20337_nnz_count_20466 = glam_release!(__D_new_new_20337_nnz_count_20466, glam_args)
        __active_20320_alt_20443 = glam_release!(__active_20320_alt_20443, glam_args)
        __active_20320_in_dense_20446 = glam_release!(__active_20320_in_dense_20446, glam_args)
        __active_20320_nnz_count_20447 = glam_release!(__active_20320_nnz_count_20447, glam_args)
        _D_new_new_20337 = glam_release!(_D_new_new_20337, glam_args)
        _D_prev_20319 = glam_release!(_D_prev_20319, glam_args)
        _G_stored_20473 = glam_release!(_G_stored_20473, glam_args)
        _G_stored_20486 = glam_release!(_G_stored_20486, glam_args)
        _active_20320 = glam_release!(_active_20320, glam_args)
        if __active_20320_in_alt_20461[]
            __active_20320_in_alt_20461 = glam_release!(__active_20320_in_alt_20461, glam_args)
        else
            __active_20320_in_alt_20461 = glam_release!(__active_20320_in_alt_20461, glam_args)
        end
        __D_new_new_20337_in_alt_20493 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_20337_in_alt_20493, D, ) = kernel_3a56b7cb50be4e328003b037a736ef31(__D_new_new_20337_in_dense_20465, D, __D_new_new_20337_in_alt_20493)
        __D_new_new_20337_in_dense_20465 = glam_release!(__D_new_new_20337_in_dense_20465, glam_args)
        if __D_new_new_20337_in_alt_20493[]
            __D_new_new_20337_in_alt_20493 = glam_release!(__D_new_new_20337_in_alt_20493, glam_args)
        else
            __D_new_new_20337_in_alt_20493 = glam_release!(__D_new_new_20337_in_alt_20493, glam_args)
        end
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
