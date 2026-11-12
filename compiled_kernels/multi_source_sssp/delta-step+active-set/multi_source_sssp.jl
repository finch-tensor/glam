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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17298 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17299 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#17298_local#17444 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#17299, D, G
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
    Finch.@finch_kernel function kernel_56b3bcecff844852b39c9c220f47a1eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#17267_local#17461 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#17266, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_c605a943585c4110a96f942ae601dda8(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17277 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17297 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17266_local#17486 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#17277_local#17489 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#17268, #condition#17297, #delta#17266, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{true, Bool}(true)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_6f12fd83add941a4b8b3de896dcc4be7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= 0.0
        v7[] := v1[]
        v8 .= true
        for v15 = 1:v9
            for v16 = 1:v10
                let v17 = v0[v16,v15]
                    v8[] &= Finch.or(isequal(v17,Inf),!((v7[] <= v17)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v8[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17279 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17285 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17268, #bucket#17278, #condition#17285, #delta#17266, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_87c9f51b74e0482e97937dbbe307bd42(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17300 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17313_alt#17340, #active#17313, #bucket#17278, #changed#17300, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_49315e41de3e402d9ffcc9a83f43ac51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17282 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17300 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17280_local#17632 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17281_local#17635 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17300_local#17638 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_in_dense#17343, #active#17313, #bucket#17278, #changed#17300, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_704e8b583eb54881bc3b4a79b68400b6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v0[v32,v31]
                    v9[v32,v31] <<Finch.initwrite(Inf)>>= v33
                    v10[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v33 >= v14[]),(v33 < v15[])),v33,Inf)
                end
            end
        end
        v11 .= Inf
        for v34 = 1:v17
            for v35 = 1:v18
                let v36 = v10[v35,v34]
                    if !isequal(v36,Inf)
                        for v37 = 1:v18
                            let v38 = v3[v37,v35]
                                if !isequal((v36 + v38),Inf)
                                    v11[v37,v34] <<min>>= (v36 + v38)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v39 = 1:v17
            for v40 = 1:v18
                v0[v40,v39] <<min>>= v11[v40,v39]
            end
        end
        v16 .= false
        for v41 = 1:v17
            for v42 = 1:v18
                v16[] |= !isequal(v0[v42,v41],v9[v42,v41])
            end
        end
        v13[] := true
        v12 .= false
        v12[] := v16[]
        return v10,v4,v13,v5,v6,v12,v7,v2,v1,v8,v0,v3
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17280_local#17723 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17281_local#17726 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_233529b9e86d40a8befc0ac82694876f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v0[v29,v28]
                    v10[v29,v28] <<Finch.initwrite(Inf)>>= v30
                    v11[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v12[]),(v30 < v13[])),v30,Inf)
                end
            end
        end
        return v3,v4,v11,v10,v5,v6,v7,v2,v1,v8,v0,v9
    end
end)

# block kernel 7
# arguments: ###active#17313_alt#17340_size#17348 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17313_alt#17340_size#17349 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17313_size#17346 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17313_size#17347 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_est#17350 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17313_use_dense#17345 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_use_dense#17345, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e0ca48e11a7f411b817fac4d92b727fe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17313_nnz_count#17344 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17313_nnz_count#17344_local#17847 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G, ##active#17313_nnz_count#17344
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_1380691a201f4541a8abe0966a3ef063(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v1[v29,v28]
                    let v31 = v0[v29,v28]
                        v11[v29,v28] := !isequal(v31,v30)
                        v13[] += !isequal(!isequal(v31,v30),false)
                    end
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v1,v3,v11,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 9
# arguments: ##active#17313_stored#17351 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17313_stored#17352 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17313_size#17353 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17313_size#17354 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_use_dense#17345 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17313_to_sparse#17355 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_to_sparse#17355, ##active#17313_use_dense#17345, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd0aa940d37f4dd68daf394cb78b973e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v17,v16,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 10
# arguments: #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_use_dense#17345 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_use_dense#17345, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_f67b14d7b2dc4e2285891324e5cc8324(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,false)
                        v12[v28,v27] <<Finch.initwrite(false)>>= v29
                    end
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_use_dense#17345 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_use_dense#17345, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_d062d4462f2f4fe1845c46807244aae4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v1[v28,v27]
                    let v30 = v0[v28,v27]
                        if !isequal(!isequal(v30,v29),false)
                            v12[v28,v27] <<Finch.initwrite(false)>>= !isequal(v30,v29)
                        end
                    end
                end
            end
        end
        return v0,v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#17313_use_dense#17345 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_in_dense#17343, ##active#17313_use_dense#17345, #D_bucket#17268, #D_prev#17301, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_146e940e6a344857947941197498ba9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v13,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17282 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_in_dense#17343, #D_prev#17301, #D_reached#17282, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_51f7945ac06940ab8c6f188f02c1aee5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v1[v31,v30]
                    let v33 = v0[v31,v30]
                        if v33
                            v2[v31,v30] := v32
                        end
                        if !isequal(v33,false)
                            if !isequal(v32,Inf)
                                for v34 = 1:v21
                                    let v35 = v3[v34,v31]
                                        if !isequal((ifelse(v33,0,Inf) + v32 + v35),Inf)
                                            v13[v34,v30] <<min>>= (ifelse(v33,0,Inf) + v32 + v35)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v6,v13,v0,v7,v8,v9,v10,v11,v12,v3
    end
end)

# block kernel 14
# arguments: ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17282 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_in_dense#17343, #D_prev#17301, #D_reached#17282, #active#17313, #bucket#17278, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7e6a3a700e3b4176b5f828058d813809(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v1[v31,v30]
                    let v33 = v0[v31,v30]
                        if v33
                            v2[v31,v30] := v32
                        end
                        if !isequal(v33,false)
                            if !isequal(v32,Inf)
                                for v34 = 1:v21
                                    let v35 = v3[v34,v31]
                                        if !isequal((ifelse(v33,0,Inf) + v32 + v35),Inf)
                                            v13[v34,v30] <<min>>= (ifelse(v33,0,Inf) + v32 + v35)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v3
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17282 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17301 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17312 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17281 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17280 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17300 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17300_local#18170 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17312, ##active#17313_alt#17340, ##active#17313_in_dense#17343, #active#17313, #bucket#17278, #changed#17300, #delta#17266, #hi#17281, #lo#17280, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_c2123913426345759e0bfea8ddf4ef2f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        v14 .= false
        for v31 = 1:v15
            for v32 = 1:v16
                v14[] |= !isequal(v0[v32,v31],v2[v32,v31])
            end
        end
        v13 .= false
        v13[] := v14[]
        return v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 16
# arguments: ##active#17313_in_dense#17343 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17313_in_alt#17356 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17313_alt#17340, ##active#17313_in_alt#17356, #active#17313, #bucket#17278, #delta#17266, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2c547e3f831f4823a1724c3e0bbc495e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17313_nnz_count#17344 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17313_nnz_count#17344_local#18199 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17313_alt#17340, #active#17313, #bucket#17278, #delta#17266, #start#17267, D, G, ##active#17313_nnz_count#17344
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_5db818b3402b4195bbe3f97fdc789beb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= false
        v8 .= 0
        for v17 = 1:v9
            for v18 = 1:v10
                let v19 = v0[v18,v17]
                    v6[v18,v17] <<Finch.initwrite(false)>>= v19
                    v8[] += !isequal(v19,false)
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v0,v6,v1,v2,v3,v4,v5,v7
    end
end)

# block kernel 18
# arguments: #bucket#17278 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17313_alt#17340 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #active#17313 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#17279 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17285 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17278_local#17669 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17267_local#17672 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17266_local#17675 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17279_local#17678 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17313_alt#17340, #active#17313, #bucket#17278, #condition#17285, #delta#17266, #start#17267, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_3ce63255709c423686df446a04526ea3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v9 .= 0
        v9[] := v0[]
        v10 .= Inf
        v10[] := v2[]
        v11 .= 0.0
        v11[] := v3[]
        v9[] += 1
        v12 .= 0
        for v21 = 1:v13
            for v22 = 1:v14
                let v23 = v1[v22,v21]
                    v12[] += Finch.and((v23 >= (v10[] + (v9[] * v11[]))),!isequal(v23,Inf))
                end
            end
        end
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v12[] > 0)
        v0 .= 0
        v0[] := v9[]
        return v4,v5,v0,v8,v3,v2,v1,v6
    end
end)

# block kernel 19
# arguments: #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17287 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17266_local#17548 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#17268, #G_H#17274, #G_L#17271, #bucket#17286, #condition#17296, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_774648ebc7a24148af1c9729fcdee86a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v0[]
        v5 .= Inf
        v6 .= Inf
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v1[v22,v21]
                    if !isequal(ifelse(!((v10[] <= v23)),v23,Inf),Inf)
                        v5[v22,v21] <<Finch.initwrite(Inf)>>= ifelse(!((v10[] <= v23)),v23,Inf)
                    end
                    if !isequal(ifelse((v10[] <= v23),v23,Inf),Inf)
                        v6[v22,v21] <<Finch.initwrite(Inf)>>= ifelse((v10[] <= v23),v23,Inf)
                    end
                end
            end
        end
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v2,v6,v5,v7,v9,v0,v3,v4
    end
end)

# block kernel 20
# arguments: #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17268, #G_H#17274, #G_L#17271, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f8fa46ce63d447a9bd29b9721bc10c85(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17288_local#18264 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17289_local#18267 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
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
    Finch.@finch_kernel function kernel_cf21cc3de4b94d42b96c0cecb81e6ae9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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

# block kernel 22
# arguments: #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#17328 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17329 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17314, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #bucket#17286, #delta#17266, #hi#17289, #init_arg#17328, #init_arg#17329, #lo#17288, #start#17267, D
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
    Finch.@finch_kernel function kernel_c26d57a9cbb34187b072098220de981f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v25 = 1:v13
            for v26 = 1:v14
                v12[v26,v25] <<Finch.initwrite(Inf)>>= v0[v26,v25]
            end
        end
        return v12,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 23
# arguments: #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17304_local#18361 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17314, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dd6c9d25c14d422da8e2c86922056dfc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                let v33 = v0[v32,v31]
                    if !isequal(v33,Inf)
                        for v34 = 1:v18
                            let v35 = v1[v34,v32]
                                if !isequal((v33 + v35),Inf)
                                    v12[v34,v31] <<min>>= (v33 + v35)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v36 = 1:v15
            for v37 = 1:v18
                v2[v37,v36] <<min>>= v12[v37,v36]
            end
        end
        v14 .= false
        for v38 = 1:v15
            for v39 = 1:v18
                v14[] |= !isequal(v2[v39,v38],v3[v39,v38])
            end
        end
        v13 .= false
        v13[] := v14[]
        return v4,v0,v5,v1,v6,v7,v13,v8,v9,v10,v11,v2
    end
end)

# block kernel 24
# arguments: ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_in_dense#17360, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7129f10ebd554c8484deb035be746302(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17288_local#18452 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17289_local#18455 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a61fc73b254849c08b8443779eabc453(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v11 .= Inf
        v12 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                let v33 = v0[v32,v31]
                    v11[v32,v31] <<Finch.initwrite(Inf)>>= v33
                    v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v33 >= v13[]),(v33 < v14[])),v33,Inf)
                end
            end
        end
        return v3,v4,v12,v11,v5,v6,v7,v8,v9,v2,v1,v10,v0
    end
end)

# block kernel 26
# arguments: ###active#17315_alt#17357_size#17365 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17315_alt#17357_size#17366 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17363 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17364 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_est#17367 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_use_dense#17362 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_use_dense#17362, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_acd0866dd31a4f6d96e1891e3073c7bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 27
# arguments: ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17315_nnz_count#17361 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17315_nnz_count#17361_local#18584 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D, ##active#17315_nnz_count#17361
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_26d29bfe0ddc4ab58cf608ec54f35e22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0
        for v31 = 1:v15
            for v32 = 1:v16
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        v12[v32,v31] := !isequal(v34,v33)
                        v14[] += !isequal(!isequal(v34,v33),false)
                    end
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v2,v1,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 28
# arguments: ##active#17315_stored#17368 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17315_stored#17369 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17315_size#17370 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17371 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17362 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17315_to_sparse#17372 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_to_sparse#17372, ##active#17315_use_dense#17362, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_43701441aeda4745b8b2f113266a3872(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v4,v5,v18,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 29
# arguments: #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17362 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_use_dense#17362, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5990170a4bd144db8da5af61a9c152e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v0[v31,v30]
                    if !isequal(v32,false)
                        v13[v31,v30] <<Finch.initwrite(false)>>= v32
                    end
                end
            end
        end
        return v1,v13,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17362 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_use_dense#17362, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_4d49f88ae9a440549a18f96fa6820eb0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= false
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v1[v31,v30]
                    let v33 = v0[v31,v30]
                        if !isequal(!isequal(v33,v32),false)
                            v13[v31,v30] <<Finch.initwrite(false)>>= !isequal(v33,v32)
                        end
                    end
                end
            end
        end
        return v0,v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#17315_use_dense#17362 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_in_dense#17360, ##active#17315_use_dense#17362, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cbca395e295c46f79fc19fa4357a61de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_in_dense#17360, #D_bucket#17268, #D_prev#17305, #D_reached#17290, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_57cc0e1c80544dabb0097de02b9fe7ab(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v1[v34,v33]
                    let v36 = v0[v34,v33]
                        if v36
                            v2[v34,v33] := v35
                        end
                        if !isequal(v36,false)
                            if !isequal(v35,Inf)
                                for v37 = 1:v22
                                    let v38 = v3[v37,v34]
                                        if !isequal((ifelse(v36,0,Inf) + v35 + v38),Inf)
                                            v14[v37,v33] <<min>>= (ifelse(v36,0,Inf) + v35 + v38)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v1,v6,v14,v7,v3,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 33
# arguments: ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_in_dense#17360, #D_bucket#17268, #D_prev#17305, #D_reached#17290, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_99203ee97351473aa3ca80c99623a64f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v1[v34,v33]
                    let v36 = v0[v34,v33]
                        if v36
                            v2[v34,v33] := v35
                        end
                        if !isequal(v36,false)
                            if !isequal(v35,Inf)
                                for v37 = 1:v22
                                    let v38 = v3[v37,v34]
                                        if !isequal((ifelse(v36,0,Inf) + v35 + v38),Inf)
                                            v14[v37,v33] <<min>>= (ifelse(v36,0,Inf) + v35 + v38)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v4,v1,v5,v14,v6,v3,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17304_local#18939 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17314, ##active#17315_alt#17357, ##active#17315_in_dense#17360, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0ae07aba81bc433c8c84fec100b7259a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        for v35 = 1:v17
            for v36 = 1:v18
                v0[v36,v35] <<min>>= v1[v36,v35]
            end
        end
        v16 .= false
        for v37 = 1:v17
            for v38 = 1:v18
                v16[] |= !isequal(v0[v38,v37],v2[v38,v37])
            end
        end
        v15 .= false
        v15[] := v16[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v15,v11,v12,v13,v14,v0
    end
end)

# block kernel 35
# arguments: ##active#17315_in_dense#17360 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_alt#17373 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17315_in_alt#17373, #D_bucket#17268, #G_H#17274, #G_L#17271, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_00b856c62d9e4c50a8d1e82a43b43eae(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#17332 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17333 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17316, #D_bucket#17268, #G_H#17274, #G_L#17271, #bucket#17286, #delta#17266, #init_arg#17332, #init_arg#17333, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_2ea96eb5ba084026a7e8f19993a65126(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        for v20 = 1:v10
            for v21 = 1:v11
                v9[v21,v20] <<Finch.initwrite(Inf)>>= v0[v21,v20]
            end
        end
        return v9,v0,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 37
# arguments: #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #init_arg#17332 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17333 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#17293 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#17287 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17286_local#19023 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17267_local#19026 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17266_local#19029 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17287_local#19032 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17316, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17317, #bucket#17286, #condition#17296, #delta#17266, #init_arg#17332, #init_arg#17333, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_af389b3a7537498e87c1d133270650bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v14 .= 0
        v14[] := v3[]
        v15 .= Inf
        v15[] := v4[]
        v16 .= 0.0
        v16[] := v5[]
        v11 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v21
                            let v36 = v1[v35,v33]
                                if !isequal((v34 + v36),Inf)
                                    v11[v35,v32] <<min>>= (v34 + v36)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v37 = 1:v18
            for v38 = 1:v21
                v2[v38,v37] <<min>>= v11[v38,v37]
            end
        end
        v14[] += 1
        v17 .= 0
        for v39 = 1:v18
            for v40 = 1:v21
                let v41 = v2[v40,v39]
                    v17[] += Finch.and((v41 >= (v15[] + (v14[] * v16[]))),!isequal(v41,Inf))
                end
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v17[] > 0)
        v3 .= 0
        v3[] := v14[]
        return v6,v0,v1,v7,v8,v3,v13,v5,v9,v10,v4,v2
    end
end)

# block kernel 38
# arguments: ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17296 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17317_alt#17390, ##active#17317_in_dense#17393, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #condition#17296, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_87d96347d2c34bfd9360ea4853731535(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b3f6014b606b46c8b4a59027755a9718(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17288_local#19208 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17289_local#19211 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17304_local#19214 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_dense#17377, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
        v23 = 1
    Finch.@finch_kernel function kernel_0a306728fe034d21982b8802f55b23d5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0.0
        v19[] := v1[]
        v20 .= 0.0
        v20[] := v2[]
        v13 .= Inf
        v14 .= Inf
        for v46 = 1:v22
            for v47 = 1:v23
                let v48 = v0[v47,v46]
                    v13[v47,v46] <<Finch.initwrite(Inf)>>= v48
                    v14[v47,v46] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v48 >= v19[]),(v48 < v20[])),v48,Inf)
                end
            end
        end
        v15 .= Inf
        v16 .= Inf
        for v49 = 1:v22
            for v50 = 1:v23
                let v51 = v14[v50,v49]
                    v15[v50,v49] <<Finch.initwrite(Inf)>>= v51
                    if !isequal(v51,Inf)
                        for v52 = 1:v23
                            let v53 = v3[v52,v50]
                                if !isequal((v51 + v53),Inf)
                                    v16[v52,v49] <<min>>= (v51 + v53)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v54 = 1:v22
            for v55 = 1:v23
                v0[v55,v54] <<min>>= v16[v55,v54]
            end
        end
        v21 .= false
        for v56 = 1:v22
            for v57 = 1:v23
                v21[] |= !isequal(v0[v57,v56],v13[v57,v56])
            end
        end
        v18[] := true
        v17 .= false
        v17[] := v21[]
        return v15,v4,v5,v18,v6,v14,v7,v3,v8,v9,v10,v17,v11,v2,v1,v12,v0
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17288_local#19275 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17289_local#19278 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_f3de3809122949e69b5db8ac1506e6b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= 0.0
        v16[] := v1[]
        v17 .= 0.0
        v17[] := v2[]
        v14 .= Inf
        v15 .= Inf
        for v40 = 1:v18
            for v41 = 1:v19
                let v42 = v0[v41,v40]
                    v14[v41,v40] <<Finch.initwrite(Inf)>>= v42
                    v15[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v42 >= v16[]),(v42 < v17[])),v42,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v2,v1,v13,v0
    end
end)

# block kernel 42
# arguments: ###active#17315_alt#17374_size#17381 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17315_alt#17374_size#17382 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17379 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17380 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_est#17383 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_use_dense#17378 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_use_dense#17378, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_172e91d054ab465cb2c70d9ed2c86ef9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v21,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 43
# arguments: ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17315_nnz_count#17361 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17315_nnz_count#17361_local#19451 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D, ##active#17315_nnz_count#17361
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d1810fbbc8064510802145e8f10edbd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= 0
        for v40 = 1:v18
            for v41 = 1:v19
                let v42 = v1[v41,v40]
                    let v43 = v0[v41,v40]
                        v15[v41,v40] := !isequal(v43,v42)
                        v17[] += !isequal(!isequal(v43,v42),false)
                    end
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v0,v2,v3,v4,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ##active#17315_stored#17384 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17315_stored#17385 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17315_size#17386 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17315_size#17387 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17378 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17315_to_sparse#17388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_to_sparse#17388, ##active#17315_use_dense#17378, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_6276d63af3be4b8c9050429641cca48c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v21,v20,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 45
# arguments: #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17378 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_use_dense#17378, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_1cc05d9022f14165a9eb52d10e4227e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v0[v40,v39]
                    if !isequal(v41,false)
                        v16[v40,v39] <<Finch.initwrite(false)>>= v41
                    end
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_use_dense#17378 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_use_dense#17378, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_53e5621fb5a74416800b9c86737529f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v1[v40,v39]
                    let v42 = v0[v40,v39]
                        if !isequal(!isequal(v42,v41),false)
                            v16[v40,v39] <<Finch.initwrite(false)>>= !isequal(v42,v41)
                        end
                    end
                end
            end
        end
        return v0,v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#17315_use_dense#17378 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_dense#17377, ##active#17315_use_dense#17378, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b1f6389e3d744452aaf16805310c0024(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_dense#17377, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #D_reached#17290, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_6ff1b574f93b4f7687434db84b86f592(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v1[v43,v42]
                    let v45 = v0[v43,v42]
                        if v45
                            v2[v43,v42] := v44
                        end
                        if !isequal(v45,false)
                            if !isequal(v44,Inf)
                                for v46 = 1:v25
                                    let v47 = v3[v46,v43]
                                        if !isequal((ifelse(v45,0,Inf) + v44 + v47),Inf)
                                            v17[v46,v42] <<min>>= (ifelse(v45,0,Inf) + v44 + v47)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v6,v7,v1,v8,v17,v9,v3,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 49
# arguments: ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_dense#17377, ##active#17317_alt#17390, #D_bucket#17268, #D_prev#17305, #D_reached#17290, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v18 = 1
        v19 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_302e98b2725a4894b0bed2f10cb85339(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v1[v43,v42]
                    let v45 = v0[v43,v42]
                        if v45
                            v2[v43,v42] := v44
                        end
                        if !isequal(v45,false)
                            if !isequal(v44,Inf)
                                for v46 = 1:v25
                                    let v47 = v3[v46,v43]
                                        if !isequal((ifelse(v45,0,Inf) + v44 + v47),Inf)
                                            v17[v46,v42] <<min>>= (ifelse(v45,0,Inf) + v44 + v47)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v0,v5,v6,v1,v7,v17,v8,v3,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17290 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17305 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17314 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17289 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17288 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#17304 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17304_local#19890 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17268_prev#17314, ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_dense#17377, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #changed#17304, #delta#17266, #hi#17289, #lo#17288, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_249104197fd547e28e70fc2655a8bf25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v44 = 1:v20
            for v45 = 1:v21
                v0[v45,v44] <<min>>= v1[v45,v44]
            end
        end
        v19 .= false
        for v46 = 1:v20
            for v47 = 1:v21
                v19[] |= !isequal(v0[v47,v46],v2[v47,v46])
            end
        end
        v18 .= false
        v18[] := v19[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v17,v0
    end
end)

# block kernel 51
# arguments: ##active#17315_in_dense#17377 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_in_alt#17389 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17315_in_alt#17389, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_151d2be56c4b4bcf83f6ae6f1b0134b0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17315_nnz_count#17361 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17315_nnz_count#17361_local#19939 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D, ##active#17315_nnz_count#17361
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_38cab8e795c1494bb1ddf42b3f69eb5d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= false
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                let v34 = v0[v33,v32]
                    v11[v33,v32] <<Finch.initwrite(false)>>= v34
                    v13[] += !isequal(v34,false)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 53
# arguments: ###active#17317_alt#17390_size#17398 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17317_alt#17390_size#17399 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17317_size#17396 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17317_size#17397 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_est#17400 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17317_use_dense#17395 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_use_dense#17395, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_369e4371f62e4664a6344a2c04aa2f9a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17317_nnz_count#17394 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17317_nnz_count#17394_local#20042 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D, ##active#17317_nnz_count#17394
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5fd1e9ecc4cb4b47b4d3979739447f27(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                let v34 = v1[v33,v32]
                    let v35 = v0[v33,v32]
                        v11[v33,v32] := !isequal(v35,v34)
                        v13[] += !isequal(!isequal(v35,v34),false)
                    end
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10,v12
    end
end)

# block kernel 55
# arguments: ##active#17317_stored#17401 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17317_stored#17402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17317_size#17403 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17317_size#17404 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_use_dense#17395 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17317_to_sparse#17405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_to_sparse#17405, ##active#17317_use_dense#17395, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f989ffcc26c1494f96ff0ee49241d0c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 56
# arguments: #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_use_dense#17395 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_use_dense#17395, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_d42bba63785e44e787ada35bbb650ed3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                let v33 = v0[v32,v31]
                    if !isequal(v33,false)
                        v12[v32,v31] <<Finch.initwrite(false)>>= v33
                    end
                end
            end
        end
        return v1,v2,v12,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_use_dense#17395 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_use_dense#17395, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_df7c066d100c4d7ca5311482b91e78ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= false
        for v31 = 1:v13
            for v32 = 1:v14
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(!isequal(v34,v33),false)
                            v12[v32,v31] <<Finch.initwrite(false)>>= !isequal(v34,v33)
                        end
                    end
                end
            end
        end
        return v0,v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#17317_use_dense#17395 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_in_dense#17393, ##active#17317_use_dense#17395, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dd712e9214a24c12b2ddaff505b06f96(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 59
# arguments: #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17293 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_in_dense#17393, #D_bucket#17268, #D_reached_heavy#17293, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_627fc7e6940841aabfc66cb883c56e9c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if v37
                            v2[v35,v34] := v36
                        end
                        if !isequal(v37,false)
                            if !isequal(v36,Inf)
                                for v38 = 1:v21
                                    let v39 = v3[v38,v35]
                                        if !isequal((ifelse(v37,0,Inf) + v36 + v39),Inf)
                                            v13[v38,v34] <<min>>= (ifelse(v37,0,Inf) + v36 + v39)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v5,v6,v1,v13,v3,v7,v8,v0,v9,v10,v11,v12
    end
end)

# block kernel 60
# arguments: ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17293 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_in_dense#17393, #D_bucket#17268, #D_reached_heavy#17293, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_af816da844454e8f8edf3c027bc69ef6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if v37
                            v2[v35,v34] := v36
                        end
                        if !isequal(v37,false)
                            if !isequal(v36,Inf)
                                for v38 = 1:v21
                                    let v39 = v3[v38,v35]
                                        if !isequal((ifelse(v37,0,Inf) + v36 + v39),Inf)
                                            v13[v38,v34] <<min>>= (ifelse(v37,0,Inf) + v36 + v39)
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v4,v0,v5,v1,v13,v3,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17293 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#17286 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17267 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17266 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17268_prev#17316 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17315_alt#17374 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_alt#17390 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17268 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17274 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17271 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17315 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #active#17317 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #remaining#17287 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17296 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17286_local#20399 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17267_local#20402 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17266_local#20405 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17287_local#20408 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17268_prev#17316, ##active#17315_alt#17374, ##active#17317_alt#17390, ##active#17317_in_dense#17393, #D_bucket#17268, #G_H#17274, #G_L#17271, #active#17315, #active#17317, #bucket#17286, #condition#17296, #delta#17266, #start#17267, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_3b3a49e79994451bb94904815c6e9ba7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v16 .= 0
        v16[] := v2[]
        v17 .= Inf
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        for v40 = 1:v20
            for v41 = 1:v21
                v0[v41,v40] <<min>>= v1[v41,v40]
            end
        end
        v16[] += 1
        v19 .= 0
        for v42 = 1:v20
            for v43 = 1:v21
                let v44 = v0[v43,v42]
                    v19[] += Finch.and((v44 >= (v17[] + (v16[] * v18[]))),!isequal(v44,Inf))
                end
            end
        end
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= (v19[] > 0)
        v2 .= 0
        v2[] := v16[]
        return v5,v6,v7,v8,v9,v10,v11,v12,v13,v2,v15,v4,v3,v0
    end
end)

# block kernel 62
# arguments: ##active#17317_in_dense#17393 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17317_in_alt#17406 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17317_in_alt#17406, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_37bb64a5edad482da79b7877fdde5167(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#17310 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17311 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17308 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#17308, #init_arg#17310, #init_arg#17311, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c23d643d33ce4488b431b5299518a7bc(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#17310 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17311 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#17318, #init_arg#17310, #init_arg#17311, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_8303744de9824b96878ecb29c64d237d(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v11 = 1:v5
            for v12 = 1:v6
                v4[v12,v11] <<Finch.initwrite(Inf)>>= v0[v12,v11]
            end
        end
        return v4,v1,v2,v0,v3
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17308 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17308_local#20472 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#17318, #active#17319, #changed#17308, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d6c370c0cc4d4b15858b06f6133ca2ad(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v0[v18,v17]
                    if !isequal(v19,Inf)
                        for v20 = 1:v8
                            v4[v20,v17] <<min>>= (v19 + v1[v20,v18])
                        end
                    end
                end
            end
        end
        for v21 = 1:v7
            for v22 = 1:v8
                v0[v22,v21] <<min>>= v4[v22,v21]
            end
        end
        v6 .= false
        for v23 = 1:v7
            for v24 = 1:v8
                v6[] |= !isequal(v0[v24,v23],v2[v24,v23])
            end
        end
        v5 .= false
        v5[] := v6[]
        return v2,v3,v5,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), #changed#17308 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17319_alt#17407, ##active#17319_in_dense#17410, #D_prev#17318, #active#17319, #changed#17308, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7f9bddca3a442d885cc3fbdfa42b05e(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: ###active#17319_alt#17407_size#17415 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17319_alt#17407_size#17416 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_size#17413 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_size#17414 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_est#17417 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_use_dense#17412 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17319_alt#17407, ##active#17319_use_dense#17412, #D_prev#17318, #active#17319, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d1f125dd6a794ef997e4b55d3c98d3e4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min((v0[] * v1[]),(v2[] * v3[]))
        v10[] := (v9[] > (0.04 * (v2[] * v3[])))
        return v4,v10,v5,v6,v7,v8
    end
end)

# block kernel 68
# arguments: #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17319_nnz_count#17411 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17319_nnz_count#17411_local#20563 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17319_alt#17407, #D_prev#17318, #active#17319, D, G, ##active#17319_nnz_count#17411
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_bf6337fbc13d44b285f23a4899cecb62(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= 0
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v1[v18,v17]
                    let v20 = v0[v18,v17]
                        v4[v18,v17] := !isequal(v20,v19)
                        v6[] += !isequal(!isequal(v20,v19),false)
                    end
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v0,v4,v1,v3,v5
    end
end)

# block kernel 69
# arguments: ##active#17319_stored#17418 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17319_stored#17419 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17319_size#17420 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_size#17421 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_use_dense#17412 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17319_to_sparse#17422 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17319_alt#17407, ##active#17319_to_sparse#17422, ##active#17319_use_dense#17412, #D_prev#17318, #active#17319, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b6539c3af2cb4b7cb9296acd09dd3a8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v9[])
        return v4,v10,v9,v5,v6,v7,v8
    end
end)

# block kernel 70
# arguments: #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), ##active#17319_use_dense#17412 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#17319_alt#17407, ##active#17319_use_dense#17412, #D_prev#17318, #active#17319, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_ef0df21d0ce64d2a99308084b733a6b9(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= false
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v0[v17,v16]
                    if !isequal(v18,false)
                        v5[v17,v16] <<Finch.initwrite(false)>>= v18
                    end
                end
            end
        end
        return v5,v1,v2,v0,v3,v4
    end
end)

# block kernel 71
# arguments: #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_use_dense#17412 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))))
# produces: ##active#17319_alt#17407, ##active#17319_use_dense#17412, #D_prev#17318, #active#17319, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_00053b9c6eec4792a0c920f31179c1de(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= false
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v1[v17,v16]
                    let v19 = v0[v17,v16]
                        if !isequal(!isequal(v19,v18),false)
                            v5[v17,v16] <<Finch.initwrite(false)>>= !isequal(v19,v18)
                        end
                    end
                end
            end
        end
        return v5,v2,v0,v3,v1,v4
    end
end)

# block kernel 72
# arguments: ##active#17319_use_dense#17412 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17319_alt#17407, ##active#17319_in_dense#17410, ##active#17319_use_dense#17412, #D_prev#17318, #active#17319, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_065623f60b92423dbf502d0ccaf083a8(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v0[]
        return v1,v6,v0,v2,v3,v4,v5
    end
end)

# block kernel 73
# arguments: #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17319_alt#17407, ##active#17319_in_dense#17410, #D_prev#17318, #active#17319, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_fb57ec3cafaa4d88b813b43aa90d979a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v14)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if v22
                            v2[v20,v19] := v21
                        end
                        if !isequal(v22,false)
                            if !isequal(v21,Inf)
                                for v23 = 1:v14
                                    v6[v23,v19] <<min>>= (ifelse(v22,0,Inf) + v21 + v3[v23,v20])
                                end
                            end
                        end
                    end
                end
            end
        end
        return v4,v5,v2,v0,v1,v6,v3
    end
end)

# block kernel 74
# arguments: ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17319_alt#17407, ##active#17319_in_dense#17410, #D_prev#17318, #active#17319, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_dc4c599aeb094a5391284a4934a63027(v0,v1,v2,v3,v4,v5,v6,v7,v8,v14)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if v22
                            v2[v20,v19] := v21
                        end
                        if !isequal(v22,false)
                            if !isequal(v21,Inf)
                                for v23 = 1:v14
                                    v6[v23,v19] <<min>>= (ifelse(v22,0,Inf) + v21 + v3[v23,v20])
                                end
                            end
                        end
                    end
                end
            end
        end
        return v0,v4,v2,v5,v1,v6,v3
    end
end)

# block kernel 75
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17318 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_alt#17407 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))), ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#17319 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17308 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17308_local#20764 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#17319_alt#17407, ##active#17319_in_dense#17410, #D_prev#17318, #active#17319, #changed#17308, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_86148e7a005b49daadac64440876808c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v21 = 1:v9
            for v22 = 1:v10
                v0[v22,v21] <<min>>= v1[v22,v21]
            end
        end
        v8 .= false
        for v23 = 1:v9
            for v24 = 1:v10
                v8[] |= !isequal(v0[v24,v23],v2[v24,v23])
            end
        end
        v7 .= false
        v7[] := v8[]
        return v3,v4,v2,v5,v7,v0,v6
    end
end)

# block kernel 76
# arguments: ##active#17319_in_dense#17410 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17319_in_alt#17423 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17319_in_alt#17423, D
# reuses kernel_37bb64a5edad482da79b7877fdde5167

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
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))
glam_alloc_9(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1, 1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function multi_source_sssp(G, S)
    local D, _ok_17298, _condition_17299, __ok_17298_local_17444, _delta_17266, _start_17267, __start_17267_local_17461, _init_arg_17269, _init_arg_17270, _D_bucket_17268, _ok_17277, _condition_17297, __delta_17266_local_17486, __ok_17277_local_17489, _bucket_17278, _remaining_17279, _condition_17285, _init_arg_17320, _init_arg_17321, _active_17313, __active_17313_nnz_count_17344, _init_arg_17341, _init_arg_17342, __active_17313_alt_17340, _lo_17280, _hi_17281, _changed_17300, _D_prev_17301, _D_reached_17282, __active_17313_in_dense_17343, __lo_17280_local_17632, __hi_17281_local_17635, __changed_17300_local_17638, __D_bucket_17268_prev_17312, __lo_17280_local_17723, __hi_17281_local_17726, __active_17313_size_17346, __active_17313_size_17347, ___active_17313_alt_17340_size_17348, ___active_17313_alt_17340_size_17349, __active_17313_est_17350, __active_17313_use_dense_17345, ___active_17313_nnz_count_17344_local_17847, __active_17313_stored_17351, __active_17313_stored_17352, __active_17313_size_17353, __active_17313_size_17354, __active_17313_to_sparse_17355, __changed_17300_local_18170, __active_17313_in_alt_17356, ___active_17313_nnz_count_17344_local_18199, __bucket_17278_local_17669, __start_17267_local_17672, __delta_17266_local_17675, __remaining_17279_local_17678, _G_L_17271, _G_H_17274, _bucket_17286, _remaining_17287, _condition_17296, __delta_17266_local_17548, _lo_17288, _hi_17289, _changed_17304, _D_prev_17305, __lo_17288_local_18264, __hi_17289_local_18267, _init_arg_17328, _init_arg_17329, __D_bucket_17268_prev_17314, _active_17315, __active_17315_nnz_count_17361, _D_reached_17290, __changed_17304_local_18361, _init_arg_17358, _init_arg_17359, __active_17315_alt_17357, __active_17315_in_dense_17360, __lo_17288_local_18452, __hi_17289_local_18455, __active_17315_size_17363, __active_17315_size_17364, ___active_17315_alt_17357_size_17365, ___active_17315_alt_17357_size_17366, __active_17315_est_17367, __active_17315_use_dense_17362, ___active_17315_nnz_count_17361_local_18584, __active_17315_stored_17368, __active_17315_stored_17369, __active_17315_size_17370, __active_17315_size_17371, __active_17315_to_sparse_17372, __changed_17304_local_18939, __active_17315_in_alt_17373, _init_arg_17332, _init_arg_17333, __D_bucket_17268_prev_17316, _active_17317, __active_17317_nnz_count_17394, _D_reached_heavy_17293, __bucket_17286_local_19023, __start_17267_local_19026, __delta_17266_local_19029, __remaining_17287_local_19032, _init_arg_17391, _init_arg_17392, __active_17317_alt_17390, __active_17317_in_dense_17393, _init_arg_17375, _init_arg_17376, __active_17315_alt_17374, __active_17315_in_dense_17377, __lo_17288_local_19208, __hi_17289_local_19211, __changed_17304_local_19214, __lo_17288_local_19275, __hi_17289_local_19278, __active_17315_size_17379, __active_17315_size_17380, ___active_17315_alt_17374_size_17381, ___active_17315_alt_17374_size_17382, __active_17315_est_17383, __active_17315_use_dense_17378, ___active_17315_nnz_count_17361_local_19451, __active_17315_stored_17384, __active_17315_stored_17385, __active_17315_size_17386, __active_17315_size_17387, __active_17315_to_sparse_17388, __changed_17304_local_19890, __active_17315_in_alt_17389, ___active_17315_nnz_count_17361_local_19939, __active_17317_size_17396, __active_17317_size_17397, ___active_17317_alt_17390_size_17398, ___active_17317_alt_17390_size_17399, __active_17317_est_17400, __active_17317_use_dense_17395, ___active_17317_nnz_count_17394_local_20042, __active_17317_stored_17401, __active_17317_stored_17402, __active_17317_size_17403, __active_17317_size_17404, __active_17317_to_sparse_17405, __bucket_17286_local_20399, __start_17267_local_20402, __delta_17266_local_20405, __remaining_17287_local_20408, __active_17317_in_alt_17406, _init_arg_17310, _init_arg_17311, _changed_17308, _D_prev_17318, _active_17319, __active_17319_nnz_count_17411, D_new, __changed_17308_local_20472, _init_arg_17408, _init_arg_17409, __active_17319_alt_17407, __active_17319_in_dense_17410, __active_17319_size_17413, __active_17319_size_17414, ___active_17319_alt_17407_size_17415, ___active_17319_alt_17407_size_17416, __active_17319_est_17417, __active_17319_use_dense_17412, ___active_17319_nnz_count_17411_local_20563, __active_17319_stored_17418, __active_17319_stored_17419, __active_17319_size_17420, __active_17319_size_17421, __active_17319_to_sparse_17422, __changed_17308_local_20764, __active_17319_in_alt_17423
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_17298 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_17299 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_17298_local_17444 = Finch.Scalar{true, Bool}(true)
    (_condition_17299, D, G, ) = kernel_56b3bcecff844852b39c9c220f47a1eb(S, G, D, _ok_17298, _condition_17299, __ok_17298_local_17444, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_17298_local_17444 = glam_release!(__ok_17298_local_17444, glam_args)
    _ok_17298 = glam_release!(_ok_17298, glam_args)
    if _condition_17299[]
        _condition_17299 = glam_release!(_condition_17299, glam_args)
        _delta_17266 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_17267 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_17267_local_17461 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_17266, _start_17267, D, G, ) = kernel_c605a943585c4110a96f942ae601dda8(D, G, _delta_17266, _start_17267, __start_17267_local_17461, finch_size(D, 0), finch_size(D, 1))
        __start_17267_local_17461 = glam_release!(__start_17267_local_17461, glam_args)
        _init_arg_17269 = glam_size(D, 0)
        _init_arg_17270 = glam_size(D, 1)
        _D_bucket_17268 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17269[]) * Int(_init_arg_17270[]))), Int(_init_arg_17270[])), Int(_init_arg_17269[])))
        _init_arg_17269 = glam_release!(_init_arg_17269, glam_args)
        _init_arg_17270 = glam_release!(_init_arg_17270, glam_args)
        _ok_17277 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_17297 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_17266_local_17486 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_17277_local_17489 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_17268, _condition_17297, _delta_17266, _start_17267, D, G, ) = kernel_6f12fd83add941a4b8b3de896dcc4be7(G, _delta_17266, _D_bucket_17268, _start_17267, D, _ok_17277, _condition_17297, __delta_17266_local_17486, __ok_17277_local_17489, finch_size(G, 0), finch_size(G, 1))
        __delta_17266_local_17486 = glam_release!(__delta_17266_local_17486, glam_args)
        __ok_17277_local_17489 = glam_release!(__ok_17277_local_17489, glam_args)
        _ok_17277 = glam_release!(_ok_17277, glam_args)
        if _condition_17297[]
            _condition_17297 = glam_release!(_condition_17297, glam_args)
            _bucket_17278 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17279 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_17268, _bucket_17278, _condition_17285, _delta_17266, _start_17267, D, G, ) = kernel_87c9f51b74e0482e97937dbbe307bd42(_D_bucket_17268, _delta_17266, _start_17267, D, G, _bucket_17278, _remaining_17279, _condition_17285)
            _remaining_17279 = glam_release!(_remaining_17279, glam_args)
            _init_arg_17320 = glam_size(_D_bucket_17268, 0)
            _init_arg_17321 = glam_size(_D_bucket_17268, 1)
            _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
            _active_17313 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17320[]) * Int(_init_arg_17321[]))), Int(_init_arg_17321[])), Int(_init_arg_17320[])))
            _init_arg_17320 = glam_release!(_init_arg_17320, glam_args)
            _init_arg_17321 = glam_release!(_init_arg_17321, glam_args)
            __active_17313_nnz_count_17344 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_17313_nnz_count_17344 = glam_release!(__active_17313_nnz_count_17344, glam_args)
            _init_arg_17341 = glam_size(_active_17313, 0)
            _init_arg_17342 = glam_size(_active_17313, 1)
            __active_17313_alt_17340 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17341[]) * Int(_init_arg_17342[]))), Int(_init_arg_17342[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17341[]) + 1)), zeros(Bool, Int(_init_arg_17341[]) * Int(_init_arg_17342[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17341[])))
            _init_arg_17341 = glam_release!(_init_arg_17341, glam_args)
            _init_arg_17342 = glam_release!(_init_arg_17342, glam_args)
            while _condition_17285[]
                _condition_17285 = glam_release!(_condition_17285, glam_args)
                _lo_17280 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17281 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17300 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17313_alt_17340, _active_17313, _bucket_17278, _changed_17300, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_49315e41de3e402d9ffcc9a83f43ac51(_start_17267, _bucket_17278, _delta_17266, __active_17313_alt_17340, _active_17313, D, G, _lo_17280, _hi_17281, _changed_17300)
                while _changed_17300[]
                    _changed_17300 = glam_release!(_changed_17300, glam_args)
                    _D_prev_17301 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17282 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17300 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_17313_in_dense_17343 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17280_local_17632 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17281_local_17635 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17300_local_17638 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, _active_17313, _bucket_17278, _changed_17300, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_704e8b583eb54881bc3b4a79b68400b6(D, _lo_17280, _hi_17281, G, __active_17313_alt_17340, _active_17313, _bucket_17278, _delta_17266, _start_17267, _D_prev_17301, _D_bucket_17268, _D_reached_17282, _changed_17300, __active_17313_in_dense_17343, __lo_17280_local_17632, __hi_17281_local_17635, __changed_17300_local_17638, finch_size(D, 0), finch_size(D, 1))
                    __changed_17300_local_17638 = glam_release!(__changed_17300_local_17638, glam_args)
                    __hi_17281_local_17635 = glam_release!(__hi_17281_local_17635, glam_args)
                    __lo_17280_local_17632 = glam_release!(__lo_17280_local_17632, glam_args)
                    _D_prev_17301 = glam_release!(_D_prev_17301, glam_args)
                    _D_reached_17282 = glam_release!(_D_reached_17282, glam_args)
                    while _changed_17300[]
                        _changed_17300 = glam_release!(_changed_17300, glam_args)
                        _D_prev_17301 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_17280_local_17723 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17281_local_17726 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_17268_prev_17312, __active_17313_alt_17340, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_233529b9e86d40a8befc0ac82694876f(D, _lo_17280, _hi_17281, __D_bucket_17268_prev_17312, __active_17313_alt_17340, _active_17313, _bucket_17278, _delta_17266, _start_17267, G, _D_prev_17301, _D_bucket_17268, __lo_17280_local_17723, __hi_17281_local_17726, finch_size(D, 0), finch_size(D, 1))
                        __active_17313_in_dense_17343 = glam_release!(__active_17313_in_dense_17343, glam_args)
                        __hi_17281_local_17726 = glam_release!(__hi_17281_local_17726, glam_args)
                        __lo_17280_local_17723 = glam_release!(__lo_17280_local_17723, glam_args)
                        __active_17313_size_17346 = glam_size(_active_17313, 0)
                        __active_17313_size_17347 = glam_size(_active_17313, 1)
                        ___active_17313_alt_17340_size_17348 = glam_size(__active_17313_alt_17340, 0)
                        ___active_17313_alt_17340_size_17349 = glam_size(__active_17313_alt_17340, 1)
                        __active_17313_est_17350 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_17313_use_dense_17345 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_e0ca48e11a7f411b817fac4d92b727fe(___active_17313_alt_17340_size_17348, ___active_17313_alt_17340_size_17349, __active_17313_size_17346, __active_17313_size_17347, __D_bucket_17268_prev_17312, __active_17313_alt_17340, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_est_17350, __active_17313_use_dense_17345)
                        ___active_17313_alt_17340_size_17348 = glam_release!(___active_17313_alt_17340_size_17348, glam_args)
                        ___active_17313_alt_17340_size_17349 = glam_release!(___active_17313_alt_17340_size_17349, glam_args)
                        __active_17313_est_17350 = glam_release!(__active_17313_est_17350, glam_args)
                        __active_17313_size_17346 = glam_release!(__active_17313_size_17346, glam_args)
                        __active_17313_size_17347 = glam_release!(__active_17313_size_17347, glam_args)
                        if __active_17313_use_dense_17345[]
                            _active_17313 = glam_release!(_active_17313, glam_args)
                            _active_17313 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_17268_prev_17312, 0), finch_size(__D_bucket_17268_prev_17312, 1), ))
                            __active_17313_nnz_count_17344 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17313_nnz_count_17344_local_17847 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17268_prev_17312, __active_17313_alt_17340, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_nnz_count_17344, ) = kernel_1380691a201f4541a8abe0966a3ef063(__D_bucket_17268_prev_17312, _D_bucket_17268, __active_17313_alt_17340, _D_prev_17301, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, _active_17313, __active_17313_nnz_count_17344, ___active_17313_nnz_count_17344_local_17847, finch_size(__D_bucket_17268_prev_17312, 0), finch_size(__D_bucket_17268_prev_17312, 1))
                            ___active_17313_nnz_count_17344_local_17847 = glam_release!(___active_17313_nnz_count_17344_local_17847, glam_args)
                            __active_17313_use_dense_17345 = glam_release!(__active_17313_use_dense_17345, glam_args)
                            __active_17313_stored_17351 = glam_nnz(_active_17313, __active_17313_nnz_count_17344, 0)
                            __active_17313_stored_17352 = glam_nnz(_active_17313, __active_17313_nnz_count_17344, 1)
                            __active_17313_nnz_count_17344 = glam_release!(__active_17313_nnz_count_17344, glam_args)
                            __active_17313_size_17353 = glam_size(_active_17313, 0)
                            __active_17313_size_17354 = glam_size(_active_17313, 1)
                            __active_17313_use_dense_17345 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_17313_to_sparse_17355 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_to_sparse_17355, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_fd0aa940d37f4dd68daf394cb78b973e(__active_17313_stored_17351, __active_17313_stored_17352, __active_17313_size_17353, __active_17313_size_17354, __D_bucket_17268_prev_17312, __active_17313_alt_17340, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_use_dense_17345, __active_17313_to_sparse_17355)
                            __active_17313_size_17353 = glam_release!(__active_17313_size_17353, glam_args)
                            __active_17313_size_17354 = glam_release!(__active_17313_size_17354, glam_args)
                            __active_17313_stored_17351 = glam_release!(__active_17313_stored_17351, glam_args)
                            __active_17313_stored_17352 = glam_release!(__active_17313_stored_17352, glam_args)
                            if __active_17313_to_sparse_17355[]
                                __active_17313_to_sparse_17355 = glam_release!(__active_17313_to_sparse_17355, glam_args)
                                __active_17313_alt_17340 = glam_release!(__active_17313_alt_17340, glam_args)
                                __active_17313_alt_17340 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_17313, 0), finch_size(_active_17313, 1), ))
                                (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_f67b14d7b2dc4e2285891324e5cc8324(_active_17313, __D_bucket_17268_prev_17312, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_alt_17340, finch_size(_active_17313, 0), finch_size(_active_17313, 1))
                            else
                                __active_17313_to_sparse_17355 = glam_release!(__active_17313_to_sparse_17355, glam_args)
                            end
                        else
                            __active_17313_alt_17340 = glam_release!(__active_17313_alt_17340, glam_args)
                            __active_17313_alt_17340 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_17268_prev_17312, 0), finch_size(__D_bucket_17268_prev_17312, 1), ))
                            (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_d062d4462f2f4fe1845c46807244aae4(__D_bucket_17268_prev_17312, _D_bucket_17268, __active_17313_use_dense_17345, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_alt_17340, finch_size(__D_bucket_17268_prev_17312, 0), finch_size(__D_bucket_17268_prev_17312, 1))
                        end
                        __active_17313_in_dense_17343 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, __active_17313_use_dense_17345, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_146e940e6a344857947941197498ba9c(__active_17313_use_dense_17345, __D_bucket_17268_prev_17312, __active_17313_alt_17340, _D_bucket_17268, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, __active_17313_in_dense_17343)
                        if __active_17313_use_dense_17345[]
                            __active_17313_use_dense_17345 = glam_release!(__active_17313_use_dense_17345, glam_args)
                            _D_reached_17282 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17313, 0), finch_size(G, 1), ))
                            (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, _D_prev_17301, _D_reached_17282, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_51f7945ac06940ab8c6f188f02c1aee5(_active_17313, _D_bucket_17268, __D_bucket_17268_prev_17312, G, __active_17313_alt_17340, __active_17313_in_dense_17343, _D_prev_17301, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, _D_reached_17282, finch_size(_active_17313, 0), finch_size(_active_17313, 1), finch_size(G, 1))
                            _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                        else
                            __active_17313_use_dense_17345 = glam_release!(__active_17313_use_dense_17345, glam_args)
                            _D_reached_17282 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17313_alt_17340, 0), finch_size(G, 1), ))
                            (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, _D_prev_17301, _D_reached_17282, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_7e6a3a700e3b4176b5f828058d813809(__active_17313_alt_17340, _D_bucket_17268, __D_bucket_17268_prev_17312, G, __active_17313_in_dense_17343, _D_prev_17301, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, _D_reached_17282, finch_size(__active_17313_alt_17340, 0), finch_size(__active_17313_alt_17340, 1), finch_size(G, 1))
                            _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                        end
                        _changed_17300 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_17300_local_18170 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, _active_17313, _bucket_17278, _changed_17300, _delta_17266, _hi_17281, _lo_17280, _start_17267, D, G, ) = kernel_c2123913426345759e0bfea8ddf4ef2f(D, _D_reached_17282, _D_prev_17301, __D_bucket_17268_prev_17312, __active_17313_alt_17340, __active_17313_in_dense_17343, _active_17313, _bucket_17278, _delta_17266, _hi_17281, _lo_17280, _start_17267, G, _changed_17300, __changed_17300_local_18170, finch_size(D, 0), finch_size(D, 1))
                        __changed_17300_local_18170 = glam_release!(__changed_17300_local_18170, glam_args)
                        _D_prev_17301 = glam_release!(_D_prev_17301, glam_args)
                        _D_reached_17282 = glam_release!(_D_reached_17282, glam_args)
                    end
                    _changed_17300 = glam_release!(_changed_17300, glam_args)
                    __active_17313_in_alt_17356 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17313_alt_17340, __active_17313_in_alt_17356, _active_17313, _bucket_17278, _delta_17266, _start_17267, D, G, ) = kernel_2c547e3f831f4823a1724c3e0bbc495e(__active_17313_in_dense_17343, __active_17313_alt_17340, _active_17313, _bucket_17278, _delta_17266, _start_17267, D, G, __active_17313_in_alt_17356)
                    __D_bucket_17268_prev_17312 = glam_release!(__D_bucket_17268_prev_17312, glam_args)
                    __active_17313_in_dense_17343 = glam_release!(__active_17313_in_dense_17343, glam_args)
                    _hi_17281 = glam_release!(_hi_17281, glam_args)
                    _lo_17280 = glam_release!(_lo_17280, glam_args)
                    if __active_17313_in_alt_17356[]
                        __active_17313_in_alt_17356 = glam_release!(__active_17313_in_alt_17356, glam_args)
                        _active_17313 = glam_release!(_active_17313, glam_args)
                        _active_17313 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__active_17313_alt_17340, 0), finch_size(__active_17313_alt_17340, 1), ))
                        __active_17313_nnz_count_17344 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_17313_nnz_count_17344_local_18199 = Finch.Scalar{0, Int64}(0)
                        (__active_17313_alt_17340, _active_17313, _bucket_17278, _delta_17266, _start_17267, D, G, __active_17313_nnz_count_17344, ) = kernel_5db818b3402b4195bbe3f97fdc789beb(__active_17313_alt_17340, _bucket_17278, _delta_17266, _start_17267, D, G, _active_17313, __active_17313_nnz_count_17344, ___active_17313_nnz_count_17344_local_18199, finch_size(__active_17313_alt_17340, 0), finch_size(__active_17313_alt_17340, 1))
                        ___active_17313_nnz_count_17344_local_18199 = glam_release!(___active_17313_nnz_count_17344_local_18199, glam_args)
                        __active_17313_nnz_count_17344 = glam_release!(__active_17313_nnz_count_17344, glam_args)
                    else
                        __active_17313_in_alt_17356 = glam_release!(__active_17313_in_alt_17356, glam_args)
                    end
                    break
                end
                _changed_17300 = glam_release!(_changed_17300, glam_args)
                _remaining_17279 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17285 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17278_local_17669 = Finch.Scalar{0, Int64}(0)
                __start_17267_local_17672 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17266_local_17675 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17279_local_17678 = Finch.Scalar{0, Int64}(0)
                (__active_17313_alt_17340, _active_17313, _bucket_17278, _condition_17285, _delta_17266, _start_17267, D, G, ) = kernel_3ce63255709c423686df446a04526ea3(_bucket_17278, D, _start_17267, _delta_17266, __active_17313_alt_17340, _active_17313, G, _remaining_17279, _condition_17285, __bucket_17278_local_17669, __start_17267_local_17672, __delta_17266_local_17675, __remaining_17279_local_17678, finch_size(D, 0), finch_size(D, 1))
                __bucket_17278_local_17669 = glam_release!(__bucket_17278_local_17669, glam_args)
                __delta_17266_local_17675 = glam_release!(__delta_17266_local_17675, glam_args)
                __remaining_17279_local_17678 = glam_release!(__remaining_17279_local_17678, glam_args)
                __start_17267_local_17672 = glam_release!(__start_17267_local_17672, glam_args)
                _hi_17281 = glam_release!(_hi_17281, glam_args)
                _lo_17280 = glam_release!(_lo_17280, glam_args)
                _remaining_17279 = glam_release!(_remaining_17279, glam_args)
            end
            _condition_17285 = glam_release!(_condition_17285, glam_args)
            __active_17313_alt_17340 = glam_release!(__active_17313_alt_17340, glam_args)
            _active_17313 = glam_release!(_active_17313, glam_args)
            _bucket_17278 = glam_release!(_bucket_17278, glam_args)
            _delta_17266 = glam_release!(_delta_17266, glam_args)
            _start_17267 = glam_release!(_start_17267, glam_args)
        else
            _condition_17297 = glam_release!(_condition_17297, glam_args)
            _G_L_17271 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_17274 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_17286 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17287 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17296 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_17266_local_17548 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _condition_17296, _delta_17266, _start_17267, D, ) = kernel_774648ebc7a24148af1c9729fcdee86a(_delta_17266, G, _D_bucket_17268, _start_17267, D, _G_L_17271, _G_H_17274, _bucket_17286, _remaining_17287, _condition_17296, __delta_17266_local_17548, finch_size(G, 0), finch_size(G, 1))
            __delta_17266_local_17548 = glam_release!(__delta_17266_local_17548, glam_args)
            _remaining_17287 = glam_release!(_remaining_17287, glam_args)
            while _condition_17296[]
                _condition_17296 = glam_release!(_condition_17296, glam_args)
                _lo_17288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_f8fa46ce63d447a9bd29b9721bc10c85(_start_17267, _bucket_17286, _delta_17266, _D_bucket_17268, _G_H_17274, _G_L_17271, D, _lo_17288, _hi_17289, _changed_17304)
                while _changed_17304[]
                    _changed_17304 = glam_release!(_changed_17304, glam_args)
                    _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                    _D_prev_17305 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __lo_17288_local_18264 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17289_local_18267 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_cf21cc3de4b94d42b96c0cecb81e6ae9(D, _lo_17288, _hi_17289, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _start_17267, _D_prev_17305, _D_bucket_17268, __lo_17288_local_18264, __hi_17289_local_18267, finch_size(D, 0), finch_size(D, 1))
                    __hi_17289_local_18267 = glam_release!(__hi_17289_local_18267, glam_args)
                    __lo_17288_local_18264 = glam_release!(__lo_17288_local_18264, glam_args)
                    _init_arg_17328 = glam_size(_D_bucket_17268, 0)
                    _init_arg_17329 = glam_size(_D_bucket_17268, 1)
                    __D_bucket_17268_prev_17314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1), ))
                    (__D_bucket_17268_prev_17314, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _hi_17289, _init_arg_17328, _init_arg_17329, _lo_17288, _start_17267, D, ) = kernel_c26d57a9cbb34187b072098220de981f(_D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _hi_17289, _init_arg_17328, _init_arg_17329, _lo_17288, _start_17267, D, __D_bucket_17268_prev_17314, finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1))
                    _active_17315 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17328[]) * Int(_init_arg_17329[]))), Int(_init_arg_17329[])), Int(_init_arg_17328[])))
                    _init_arg_17328 = glam_release!(_init_arg_17328, glam_args)
                    _init_arg_17329 = glam_release!(_init_arg_17329, glam_args)
                    __active_17315_nnz_count_17361 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_17315_nnz_count_17361 = glam_release!(__active_17315_nnz_count_17361, glam_args)
                    _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17268, 0), finch_size(_G_L_17271, 1), ))
                    _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __changed_17304_local_18361 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17268_prev_17314, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_dd6c9d25c14d422da8e2c86922056dfc(_D_bucket_17268, _G_L_17271, D, _D_prev_17305, __D_bucket_17268_prev_17314, _G_H_17274, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, _D_reached_17290, _changed_17304, __changed_17304_local_18361, finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1), finch_size(_G_L_17271, 1))
                    __changed_17304_local_18361 = glam_release!(__changed_17304_local_18361, glam_args)
                    _D_prev_17305 = glam_release!(_D_prev_17305, glam_args)
                    _D_reached_17290 = glam_release!(_D_reached_17290, glam_args)
                    _init_arg_17358 = glam_size(_active_17315, 0)
                    _init_arg_17359 = glam_size(_active_17315, 1)
                    __active_17315_alt_17357 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17358[]) * Int(_init_arg_17359[]))), Int(_init_arg_17359[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17358[]) + 1)), zeros(Bool, Int(_init_arg_17358[]) * Int(_init_arg_17359[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17358[])))
                    _init_arg_17358 = glam_release!(_init_arg_17358, glam_args)
                    _init_arg_17359 = glam_release!(_init_arg_17359, glam_args)
                    __active_17315_in_dense_17360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_7129f10ebd554c8484deb035be746302(__D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_in_dense_17360)
                    while _changed_17304[]
                        _changed_17304 = glam_release!(_changed_17304, glam_args)
                        _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                        _D_prev_17305 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_17288_local_18452 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17289_local_18455 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_a61fc73b254849c08b8443779eabc453(D, _lo_17288, _hi_17289, __D_bucket_17268_prev_17314, __active_17315_alt_17357, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _start_17267, _D_prev_17305, _D_bucket_17268, __lo_17288_local_18452, __hi_17289_local_18455, finch_size(D, 0), finch_size(D, 1))
                        __active_17315_in_dense_17360 = glam_release!(__active_17315_in_dense_17360, glam_args)
                        __hi_17289_local_18455 = glam_release!(__hi_17289_local_18455, glam_args)
                        __lo_17288_local_18452 = glam_release!(__lo_17288_local_18452, glam_args)
                        __active_17315_size_17363 = glam_size(_active_17315, 0)
                        __active_17315_size_17364 = glam_size(_active_17315, 1)
                        ___active_17315_alt_17357_size_17365 = glam_size(__active_17315_alt_17357, 0)
                        ___active_17315_alt_17357_size_17366 = glam_size(__active_17315_alt_17357, 1)
                        __active_17315_est_17367 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        __active_17315_use_dense_17362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_acd0866dd31a4f6d96e1891e3073c7bf(___active_17315_alt_17357_size_17365, ___active_17315_alt_17357_size_17366, __active_17315_size_17363, __active_17315_size_17364, __D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_est_17367, __active_17315_use_dense_17362)
                        ___active_17315_alt_17357_size_17365 = glam_release!(___active_17315_alt_17357_size_17365, glam_args)
                        ___active_17315_alt_17357_size_17366 = glam_release!(___active_17315_alt_17357_size_17366, glam_args)
                        __active_17315_est_17367 = glam_release!(__active_17315_est_17367, glam_args)
                        __active_17315_size_17363 = glam_release!(__active_17315_size_17363, glam_args)
                        __active_17315_size_17364 = glam_release!(__active_17315_size_17364, glam_args)
                        if __active_17315_use_dense_17362[]
                            _active_17315 = glam_release!(_active_17315, glam_args)
                            _active_17315 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1), ))
                            __active_17315_nnz_count_17361 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17315_nnz_count_17361_local_18584 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_nnz_count_17361, ) = kernel_26d29bfe0ddc4ab58cf608ec54f35e22(__D_bucket_17268_prev_17314, _D_bucket_17268, __active_17315_alt_17357, _D_prev_17305, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _active_17315, __active_17315_nnz_count_17361, ___active_17315_nnz_count_17361_local_18584, finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1))
                            ___active_17315_nnz_count_17361_local_18584 = glam_release!(___active_17315_nnz_count_17361_local_18584, glam_args)
                            __active_17315_use_dense_17362 = glam_release!(__active_17315_use_dense_17362, glam_args)
                            __active_17315_stored_17368 = glam_nnz(_active_17315, __active_17315_nnz_count_17361, 0)
                            __active_17315_stored_17369 = glam_nnz(_active_17315, __active_17315_nnz_count_17361, 1)
                            __active_17315_nnz_count_17361 = glam_release!(__active_17315_nnz_count_17361, glam_args)
                            __active_17315_size_17370 = glam_size(_active_17315, 0)
                            __active_17315_size_17371 = glam_size(_active_17315, 1)
                            __active_17315_use_dense_17362 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_17315_to_sparse_17372 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_to_sparse_17372, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_43701441aeda4745b8b2f113266a3872(__active_17315_stored_17368, __active_17315_stored_17369, __active_17315_size_17370, __active_17315_size_17371, __D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_use_dense_17362, __active_17315_to_sparse_17372)
                            __active_17315_size_17370 = glam_release!(__active_17315_size_17370, glam_args)
                            __active_17315_size_17371 = glam_release!(__active_17315_size_17371, glam_args)
                            __active_17315_stored_17368 = glam_release!(__active_17315_stored_17368, glam_args)
                            __active_17315_stored_17369 = glam_release!(__active_17315_stored_17369, glam_args)
                            if __active_17315_to_sparse_17372[]
                                __active_17315_to_sparse_17372 = glam_release!(__active_17315_to_sparse_17372, glam_args)
                                __active_17315_alt_17357 = glam_release!(__active_17315_alt_17357, glam_args)
                                __active_17315_alt_17357 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_17315, 0), finch_size(_active_17315, 1), ))
                                (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_5990170a4bd144db8da5af61a9c152e0(_active_17315, __D_bucket_17268_prev_17314, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_alt_17357, finch_size(_active_17315, 0), finch_size(_active_17315, 1))
                            else
                                __active_17315_to_sparse_17372 = glam_release!(__active_17315_to_sparse_17372, glam_args)
                            end
                        else
                            __active_17315_alt_17357 = glam_release!(__active_17315_alt_17357, glam_args)
                            __active_17315_alt_17357 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1), ))
                            (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_4d49f88ae9a440549a18f96fa6820eb0(__D_bucket_17268_prev_17314, _D_bucket_17268, __active_17315_use_dense_17362, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_alt_17357, finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1))
                        end
                        __active_17315_in_dense_17360 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, __active_17315_use_dense_17362, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_cbca395e295c46f79fc19fa4357a61de(__active_17315_use_dense_17362, __D_bucket_17268_prev_17314, __active_17315_alt_17357, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_in_dense_17360)
                        if __active_17315_use_dense_17362[]
                            __active_17315_use_dense_17362 = glam_release!(__active_17315_use_dense_17362, glam_args)
                            _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17315, 0), finch_size(_G_L_17271, 1), ))
                            (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_bucket_17268, _D_prev_17305, _D_reached_17290, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_57cc0e1c80544dabb0097de02b9fe7ab(_active_17315, _D_bucket_17268, __D_bucket_17268_prev_17314, _G_L_17271, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_prev_17305, _G_H_17274, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _D_reached_17290, finch_size(_active_17315, 0), finch_size(_active_17315, 1), finch_size(_G_L_17271, 1))
                        else
                            __active_17315_use_dense_17362 = glam_release!(__active_17315_use_dense_17362, glam_args)
                            _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17315_alt_17357, 0), finch_size(_G_L_17271, 1), ))
                            (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_bucket_17268, _D_prev_17305, _D_reached_17290, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_99203ee97351473aa3ca80c99623a64f(__active_17315_alt_17357, _D_bucket_17268, __D_bucket_17268_prev_17314, _G_L_17271, __active_17315_in_dense_17360, _D_prev_17305, _G_H_17274, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _D_reached_17290, finch_size(__active_17315_alt_17357, 0), finch_size(__active_17315_alt_17357, 1), finch_size(_G_L_17271, 1))
                        end
                        _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_17304_local_18939 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_0ae07aba81bc433c8c84fec100b7259a(D, _D_reached_17290, _D_prev_17305, __D_bucket_17268_prev_17314, __active_17315_alt_17357, __active_17315_in_dense_17360, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, _changed_17304, __changed_17304_local_18939, finch_size(D, 0), finch_size(D, 1))
                        __changed_17304_local_18939 = glam_release!(__changed_17304_local_18939, glam_args)
                        _D_prev_17305 = glam_release!(_D_prev_17305, glam_args)
                        _D_reached_17290 = glam_release!(_D_reached_17290, glam_args)
                    end
                    _changed_17304 = glam_release!(_changed_17304, glam_args)
                    __active_17315_in_alt_17373 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17315_in_alt_17373, _D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_00b856c62d9e4c50a8d1e82a43b43eae(__active_17315_in_dense_17360, _D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _start_17267, D, __active_17315_in_alt_17373)
                    __D_bucket_17268_prev_17314 = glam_release!(__D_bucket_17268_prev_17314, glam_args)
                    __active_17315_alt_17357 = glam_release!(__active_17315_alt_17357, glam_args)
                    __active_17315_in_dense_17360 = glam_release!(__active_17315_in_dense_17360, glam_args)
                    _active_17315 = glam_release!(_active_17315, glam_args)
                    _hi_17289 = glam_release!(_hi_17289, glam_args)
                    _lo_17288 = glam_release!(_lo_17288, glam_args)
                    if __active_17315_in_alt_17373[]
                        __active_17315_in_alt_17373 = glam_release!(__active_17315_in_alt_17373, glam_args)
                    else
                        __active_17315_in_alt_17373 = glam_release!(__active_17315_in_alt_17373, glam_args)
                    end
                    break
                end
                _changed_17304 = glam_release!(_changed_17304, glam_args)
                _init_arg_17332 = glam_size(_D_bucket_17268, 0)
                _hi_17289 = glam_release!(_hi_17289, glam_args)
                _lo_17288 = glam_release!(_lo_17288, glam_args)
                _init_arg_17333 = glam_size(_D_bucket_17268, 1)
                __D_bucket_17268_prev_17316 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1), ))
                (__D_bucket_17268_prev_17316, _D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _init_arg_17332, _init_arg_17333, _start_17267, D, ) = kernel_2ea96eb5ba084026a7e8f19993a65126(_D_bucket_17268, _G_H_17274, _G_L_17271, _bucket_17286, _delta_17266, _init_arg_17332, _init_arg_17333, _start_17267, D, __D_bucket_17268_prev_17316, finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1))
                _active_17317 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17332[]) * Int(_init_arg_17333[]))), Int(_init_arg_17333[])), Int(_init_arg_17332[])))
                __active_17317_nnz_count_17394 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_17317_nnz_count_17394 = glam_release!(__active_17317_nnz_count_17394, glam_args)
                _D_reached_heavy_17293 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17268, 0), finch_size(_G_H_17274, 1), ))
                _remaining_17287 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17296 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17286_local_19023 = Finch.Scalar{0, Int64}(0)
                __start_17267_local_19026 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17266_local_19029 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17287_local_19032 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_17268_prev_17316, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17317, _bucket_17286, _condition_17296, _delta_17266, _init_arg_17332, _init_arg_17333, _start_17267, D, ) = kernel_af389b3a7537498e87c1d133270650bf(_D_bucket_17268, _G_H_17274, D, _bucket_17286, _start_17267, _delta_17266, __D_bucket_17268_prev_17316, _G_L_17271, _active_17317, _init_arg_17332, _init_arg_17333, _D_reached_heavy_17293, _remaining_17287, _condition_17296, __bucket_17286_local_19023, __start_17267_local_19026, __delta_17266_local_19029, __remaining_17287_local_19032, finch_size(_D_bucket_17268, 0), finch_size(_D_bucket_17268, 1), finch_size(_G_H_17274, 1))
                __bucket_17286_local_19023 = glam_release!(__bucket_17286_local_19023, glam_args)
                __delta_17266_local_19029 = glam_release!(__delta_17266_local_19029, glam_args)
                __remaining_17287_local_19032 = glam_release!(__remaining_17287_local_19032, glam_args)
                __start_17267_local_19026 = glam_release!(__start_17267_local_19026, glam_args)
                _D_reached_heavy_17293 = glam_release!(_D_reached_heavy_17293, glam_args)
                _remaining_17287 = glam_release!(_remaining_17287, glam_args)
                _active_17315 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17332[]) * Int(_init_arg_17333[]))), Int(_init_arg_17333[])), Int(_init_arg_17332[])))
                _init_arg_17332 = glam_release!(_init_arg_17332, glam_args)
                _init_arg_17333 = glam_release!(_init_arg_17333, glam_args)
                __active_17315_nnz_count_17361 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_17315_nnz_count_17361 = glam_release!(__active_17315_nnz_count_17361, glam_args)
                _init_arg_17391 = glam_size(_active_17317, 0)
                _init_arg_17392 = glam_size(_active_17317, 1)
                __active_17317_alt_17390 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17391[]) * Int(_init_arg_17392[]))), Int(_init_arg_17392[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17391[]) + 1)), zeros(Bool, Int(_init_arg_17391[]) * Int(_init_arg_17392[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17391[])))
                _init_arg_17391 = glam_release!(_init_arg_17391, glam_args)
                _init_arg_17392 = glam_release!(_init_arg_17392, glam_args)
                __active_17317_in_dense_17393 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_17268_prev_17316, __active_17317_alt_17390, __active_17317_in_dense_17393, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _condition_17296, _delta_17266, _start_17267, D, ) = kernel_87d96347d2c34bfd9360ea4853731535(__D_bucket_17268_prev_17316, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _condition_17296, _delta_17266, _start_17267, D, __active_17317_in_dense_17393)
                _init_arg_17375 = glam_size(_active_17315, 0)
                _init_arg_17376 = glam_size(_active_17315, 1)
                __active_17315_alt_17374 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17375[]) * Int(_init_arg_17376[]))), Int(_init_arg_17376[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17375[]) + 1)), zeros(Bool, Int(_init_arg_17375[]) * Int(_init_arg_17376[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17375[])))
                _init_arg_17375 = glam_release!(_init_arg_17375, glam_args)
                _init_arg_17376 = glam_release!(_init_arg_17376, glam_args)
                while _condition_17296[]
                    _condition_17296 = glam_release!(_condition_17296, glam_args)
                    _lo_17288 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_17289 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_b3f6014b606b46c8b4a59027755a9718(_start_17267, _bucket_17286, _delta_17266, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, D, _lo_17288, _hi_17289, _changed_17304)
                    __active_17317_in_dense_17393 = glam_release!(__active_17317_in_dense_17393, glam_args)
                    while _changed_17304[]
                        _changed_17304 = glam_release!(_changed_17304, glam_args)
                        _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                        _D_prev_17305 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_17268_prev_17314 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_17315_in_dense_17377 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17288_local_19208 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17289_local_19211 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17304_local_19214 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_0a306728fe034d21982b8802f55b23d5(D, _lo_17288, _hi_17289, _G_L_17271, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _G_H_17274, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, _D_prev_17305, _D_bucket_17268, __D_bucket_17268_prev_17314, _D_reached_17290, _changed_17304, __active_17315_in_dense_17377, __lo_17288_local_19208, __hi_17289_local_19211, __changed_17304_local_19214, finch_size(D, 0), finch_size(D, 1))
                        __changed_17304_local_19214 = glam_release!(__changed_17304_local_19214, glam_args)
                        __hi_17289_local_19211 = glam_release!(__hi_17289_local_19211, glam_args)
                        __lo_17288_local_19208 = glam_release!(__lo_17288_local_19208, glam_args)
                        _D_prev_17305 = glam_release!(_D_prev_17305, glam_args)
                        _D_reached_17290 = glam_release!(_D_reached_17290, glam_args)
                        while _changed_17304[]
                            _changed_17304 = glam_release!(_changed_17304, glam_args)
                            _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                            _D_prev_17305 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_17268 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            __lo_17288_local_19275 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_17289_local_19278 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_f3de3809122949e69b5db8ac1506e6b2(D, _lo_17288, _hi_17289, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, _D_prev_17305, _D_bucket_17268, __lo_17288_local_19275, __hi_17289_local_19278, finch_size(D, 0), finch_size(D, 1))
                            __active_17315_in_dense_17377 = glam_release!(__active_17315_in_dense_17377, glam_args)
                            __hi_17289_local_19278 = glam_release!(__hi_17289_local_19278, glam_args)
                            __lo_17288_local_19275 = glam_release!(__lo_17288_local_19275, glam_args)
                            __active_17315_size_17379 = glam_size(_active_17315, 0)
                            __active_17315_size_17380 = glam_size(_active_17315, 1)
                            ___active_17315_alt_17374_size_17381 = glam_size(__active_17315_alt_17374, 0)
                            ___active_17315_alt_17374_size_17382 = glam_size(__active_17315_alt_17374, 1)
                            __active_17315_est_17383 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            __active_17315_use_dense_17378 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_172e91d054ab465cb2c70d9ed2c86ef9(___active_17315_alt_17374_size_17381, ___active_17315_alt_17374_size_17382, __active_17315_size_17379, __active_17315_size_17380, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_est_17383, __active_17315_use_dense_17378)
                            ___active_17315_alt_17374_size_17381 = glam_release!(___active_17315_alt_17374_size_17381, glam_args)
                            ___active_17315_alt_17374_size_17382 = glam_release!(___active_17315_alt_17374_size_17382, glam_args)
                            __active_17315_est_17383 = glam_release!(__active_17315_est_17383, glam_args)
                            __active_17315_size_17379 = glam_release!(__active_17315_size_17379, glam_args)
                            __active_17315_size_17380 = glam_release!(__active_17315_size_17380, glam_args)
                            if __active_17315_use_dense_17378[]
                                _active_17315 = glam_release!(_active_17315, glam_args)
                                _active_17315 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1), ))
                                __active_17315_nnz_count_17361 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___active_17315_nnz_count_17361_local_19451 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_nnz_count_17361, ) = kernel_d1810fbbc8064510802145e8f10edbd1(__D_bucket_17268_prev_17314, _D_bucket_17268, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _active_17315, __active_17315_nnz_count_17361, ___active_17315_nnz_count_17361_local_19451, finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1))
                                ___active_17315_nnz_count_17361_local_19451 = glam_release!(___active_17315_nnz_count_17361_local_19451, glam_args)
                                __active_17315_use_dense_17378 = glam_release!(__active_17315_use_dense_17378, glam_args)
                                __active_17315_stored_17384 = glam_nnz(_active_17315, __active_17315_nnz_count_17361, 0)
                                __active_17315_stored_17385 = glam_nnz(_active_17315, __active_17315_nnz_count_17361, 1)
                                __active_17315_nnz_count_17361 = glam_release!(__active_17315_nnz_count_17361, glam_args)
                                __active_17315_size_17386 = glam_size(_active_17315, 0)
                                __active_17315_size_17387 = glam_size(_active_17315, 1)
                                __active_17315_use_dense_17378 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_17315_to_sparse_17388 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_to_sparse_17388, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_6276d63af3be4b8c9050429641cca48c(__active_17315_stored_17384, __active_17315_stored_17385, __active_17315_size_17386, __active_17315_size_17387, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_use_dense_17378, __active_17315_to_sparse_17388)
                                __active_17315_size_17386 = glam_release!(__active_17315_size_17386, glam_args)
                                __active_17315_size_17387 = glam_release!(__active_17315_size_17387, glam_args)
                                __active_17315_stored_17384 = glam_release!(__active_17315_stored_17384, glam_args)
                                __active_17315_stored_17385 = glam_release!(__active_17315_stored_17385, glam_args)
                                if __active_17315_to_sparse_17388[]
                                    __active_17315_to_sparse_17388 = glam_release!(__active_17315_to_sparse_17388, glam_args)
                                    __active_17315_alt_17374 = glam_release!(__active_17315_alt_17374, glam_args)
                                    __active_17315_alt_17374 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_17315, 0), finch_size(_active_17315, 1), ))
                                    (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_1cc05d9022f14165a9eb52d10e4227e0(_active_17315, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_alt_17374, finch_size(_active_17315, 0), finch_size(_active_17315, 1))
                                else
                                    __active_17315_to_sparse_17388 = glam_release!(__active_17315_to_sparse_17388, glam_args)
                                end
                            else
                                __active_17315_alt_17374 = glam_release!(__active_17315_alt_17374, glam_args)
                                __active_17315_alt_17374 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1), ))
                                (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_53e5621fb5a74416800b9c86737529f4(__D_bucket_17268_prev_17314, _D_bucket_17268, __D_bucket_17268_prev_17316, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_alt_17374, finch_size(__D_bucket_17268_prev_17314, 0), finch_size(__D_bucket_17268_prev_17314, 1))
                            end
                            __active_17315_in_dense_17377 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17315_use_dense_17378, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_b1f6389e3d744452aaf16805310c0024(__active_17315_use_dense_17378, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, __active_17315_in_dense_17377)
                            if __active_17315_use_dense_17378[]
                                __active_17315_use_dense_17378 = glam_release!(__active_17315_use_dense_17378, glam_args)
                                _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17315, 0), finch_size(_G_L_17271, 1), ))
                                (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _D_reached_17290, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_6ff1b574f93b4f7687434db84b86f592(_active_17315, _D_bucket_17268, __D_bucket_17268_prev_17314, _G_L_17271, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_prev_17305, _G_H_17274, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _D_reached_17290, finch_size(_active_17315, 0), finch_size(_active_17315, 1), finch_size(_G_L_17271, 1))
                            else
                                __active_17315_use_dense_17378 = glam_release!(__active_17315_use_dense_17378, glam_args)
                                _D_reached_17290 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17315_alt_17374, 0), finch_size(_G_L_17271, 1), ))
                                (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_bucket_17268, _D_prev_17305, _D_reached_17290, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_302e98b2725a4894b0bed2f10cb85339(__active_17315_alt_17374, _D_bucket_17268, __D_bucket_17268_prev_17314, _G_L_17271, __D_bucket_17268_prev_17316, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_prev_17305, _G_H_17274, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, _D_reached_17290, finch_size(__active_17315_alt_17374, 0), finch_size(__active_17315_alt_17374, 1), finch_size(_G_L_17271, 1))
                            end
                            _changed_17304 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __changed_17304_local_19890 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _changed_17304, _delta_17266, _hi_17289, _lo_17288, _start_17267, D, ) = kernel_249104197fd547e28e70fc2655a8bf25(D, _D_reached_17290, _D_prev_17305, __D_bucket_17268_prev_17314, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_dense_17377, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _hi_17289, _lo_17288, _start_17267, _changed_17304, __changed_17304_local_19890, finch_size(D, 0), finch_size(D, 1))
                            __changed_17304_local_19890 = glam_release!(__changed_17304_local_19890, glam_args)
                            _D_prev_17305 = glam_release!(_D_prev_17305, glam_args)
                            _D_reached_17290 = glam_release!(_D_reached_17290, glam_args)
                        end
                        _changed_17304 = glam_release!(_changed_17304, glam_args)
                        __active_17315_in_alt_17389 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17315_in_alt_17389, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_151d2be56c4b4bcf83f6ae6f1b0134b0(__active_17315_in_dense_17377, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17315_in_alt_17389)
                        __D_bucket_17268_prev_17314 = glam_release!(__D_bucket_17268_prev_17314, glam_args)
                        __active_17315_in_dense_17377 = glam_release!(__active_17315_in_dense_17377, glam_args)
                        _hi_17289 = glam_release!(_hi_17289, glam_args)
                        _lo_17288 = glam_release!(_lo_17288, glam_args)
                        if __active_17315_in_alt_17389[]
                            __active_17315_in_alt_17389 = glam_release!(__active_17315_in_alt_17389, glam_args)
                            _active_17315 = glam_release!(_active_17315, glam_args)
                            _active_17315 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__active_17315_alt_17374, 0), finch_size(__active_17315_alt_17374, 1), ))
                            __active_17315_nnz_count_17361 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17315_nnz_count_17361_local_19939 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17315_nnz_count_17361, ) = kernel_38cab8e795c1494bb1ddf42b3f69eb5d(__active_17315_alt_17374, __D_bucket_17268_prev_17316, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, _active_17315, __active_17315_nnz_count_17361, ___active_17315_nnz_count_17361_local_19939, finch_size(__active_17315_alt_17374, 0), finch_size(__active_17315_alt_17374, 1))
                            ___active_17315_nnz_count_17361_local_19939 = glam_release!(___active_17315_nnz_count_17361_local_19939, glam_args)
                            __active_17315_nnz_count_17361 = glam_release!(__active_17315_nnz_count_17361, glam_args)
                        else
                            __active_17315_in_alt_17389 = glam_release!(__active_17315_in_alt_17389, glam_args)
                        end
                        break
                    end
                    _changed_17304 = glam_release!(_changed_17304, glam_args)
                    __active_17317_size_17396 = glam_size(_active_17317, 0)
                    _hi_17289 = glam_release!(_hi_17289, glam_args)
                    _lo_17288 = glam_release!(_lo_17288, glam_args)
                    __active_17317_size_17397 = glam_size(_active_17317, 1)
                    ___active_17317_alt_17390_size_17398 = glam_size(__active_17317_alt_17390, 0)
                    ___active_17317_alt_17390_size_17399 = glam_size(__active_17317_alt_17390, 1)
                    __active_17317_est_17400 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    __active_17317_use_dense_17395 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_369e4371f62e4664a6344a2c04aa2f9a(___active_17317_alt_17390_size_17398, ___active_17317_alt_17390_size_17399, __active_17317_size_17396, __active_17317_size_17397, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_est_17400, __active_17317_use_dense_17395)
                    ___active_17317_alt_17390_size_17398 = glam_release!(___active_17317_alt_17390_size_17398, glam_args)
                    ___active_17317_alt_17390_size_17399 = glam_release!(___active_17317_alt_17390_size_17399, glam_args)
                    __active_17317_est_17400 = glam_release!(__active_17317_est_17400, glam_args)
                    __active_17317_size_17396 = glam_release!(__active_17317_size_17396, glam_args)
                    __active_17317_size_17397 = glam_release!(__active_17317_size_17397, glam_args)
                    if __active_17317_use_dense_17395[]
                        _active_17317 = glam_release!(_active_17317, glam_args)
                        _active_17317 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_17268_prev_17316, 0), finch_size(__D_bucket_17268_prev_17316, 1), ))
                        __active_17317_nnz_count_17394 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_17317_nnz_count_17394_local_20042 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_nnz_count_17394, ) = kernel_5fd1e9ecc4cb4b47b4d3979739447f27(__D_bucket_17268_prev_17316, _D_bucket_17268, __active_17315_alt_17374, __active_17317_alt_17390, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _start_17267, D, _active_17317, __active_17317_nnz_count_17394, ___active_17317_nnz_count_17394_local_20042, finch_size(__D_bucket_17268_prev_17316, 0), finch_size(__D_bucket_17268_prev_17316, 1))
                        ___active_17317_nnz_count_17394_local_20042 = glam_release!(___active_17317_nnz_count_17394_local_20042, glam_args)
                        __active_17317_use_dense_17395 = glam_release!(__active_17317_use_dense_17395, glam_args)
                        __active_17317_stored_17401 = glam_nnz(_active_17317, __active_17317_nnz_count_17394, 0)
                        __active_17317_stored_17402 = glam_nnz(_active_17317, __active_17317_nnz_count_17394, 1)
                        __active_17317_nnz_count_17394 = glam_release!(__active_17317_nnz_count_17394, glam_args)
                        __active_17317_size_17403 = glam_size(_active_17317, 0)
                        __active_17317_size_17404 = glam_size(_active_17317, 1)
                        __active_17317_use_dense_17395 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_17317_to_sparse_17405 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_to_sparse_17405, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_f989ffcc26c1494f96ff0ee49241d0c8(__active_17317_stored_17401, __active_17317_stored_17402, __active_17317_size_17403, __active_17317_size_17404, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_use_dense_17395, __active_17317_to_sparse_17405)
                        __active_17317_size_17403 = glam_release!(__active_17317_size_17403, glam_args)
                        __active_17317_size_17404 = glam_release!(__active_17317_size_17404, glam_args)
                        __active_17317_stored_17401 = glam_release!(__active_17317_stored_17401, glam_args)
                        __active_17317_stored_17402 = glam_release!(__active_17317_stored_17402, glam_args)
                        if __active_17317_to_sparse_17405[]
                            __active_17317_to_sparse_17405 = glam_release!(__active_17317_to_sparse_17405, glam_args)
                            __active_17317_alt_17390 = glam_release!(__active_17317_alt_17390, glam_args)
                            __active_17317_alt_17390 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_17317, 0), finch_size(_active_17317, 1), ))
                            (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_d42bba63785e44e787ada35bbb650ed3(_active_17317, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_alt_17390, finch_size(_active_17317, 0), finch_size(_active_17317, 1))
                        else
                            __active_17317_to_sparse_17405 = glam_release!(__active_17317_to_sparse_17405, glam_args)
                        end
                    else
                        __active_17317_alt_17390 = glam_release!(__active_17317_alt_17390, glam_args)
                        __active_17317_alt_17390 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_17268_prev_17316, 0), finch_size(__D_bucket_17268_prev_17316, 1), ))
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_df7c066d100c4d7ca5311482b91e78ed(__D_bucket_17268_prev_17316, _D_bucket_17268, __active_17315_alt_17374, __active_17317_use_dense_17395, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_alt_17390, finch_size(__D_bucket_17268_prev_17316, 0), finch_size(__D_bucket_17268_prev_17316, 1))
                    end
                    __active_17317_in_dense_17393 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, __active_17317_use_dense_17395, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_dd712e9214a24c12b2ddaff505b06f96(__active_17317_use_dense_17395, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, __active_17317_in_dense_17393)
                    if __active_17317_use_dense_17395[]
                        __active_17317_use_dense_17395 = glam_release!(__active_17317_use_dense_17395, glam_args)
                        _D_reached_heavy_17293 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17317, 0), finch_size(_G_H_17274, 1), ))
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, _D_bucket_17268, _D_reached_heavy_17293, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_627fc7e6940841aabfc66cb883c56e9c(_active_17317, _D_bucket_17268, __D_bucket_17268_prev_17316, _G_H_17274, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, _G_L_17271, _active_17315, _bucket_17286, _delta_17266, _start_17267, D, _D_reached_heavy_17293, finch_size(_active_17317, 0), finch_size(_active_17317, 1), finch_size(_G_H_17274, 1))
                    else
                        __active_17317_use_dense_17395 = glam_release!(__active_17317_use_dense_17395, glam_args)
                        _D_reached_heavy_17293 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17317_alt_17390, 0), finch_size(_G_H_17274, 1), ))
                        (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, _D_bucket_17268, _D_reached_heavy_17293, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, ) = kernel_af816da844454e8f8edf3c027bc69ef6(__active_17317_alt_17390, _D_bucket_17268, __D_bucket_17268_prev_17316, _G_H_17274, __active_17315_alt_17374, __active_17317_in_dense_17393, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _delta_17266, _start_17267, D, _D_reached_heavy_17293, finch_size(__active_17317_alt_17390, 0), finch_size(__active_17317_alt_17390, 1), finch_size(_G_H_17274, 1))
                    end
                    _remaining_17287 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_17296 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_17286_local_20399 = Finch.Scalar{0, Int64}(0)
                    __start_17267_local_20402 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_17266_local_20405 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_17287_local_20408 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _bucket_17286, _condition_17296, _delta_17266, _start_17267, D, ) = kernel_3b3a49e79994451bb94904815c6e9ba7(D, _D_reached_heavy_17293, _bucket_17286, _start_17267, _delta_17266, __D_bucket_17268_prev_17316, __active_17315_alt_17374, __active_17317_alt_17390, __active_17317_in_dense_17393, _D_bucket_17268, _G_H_17274, _G_L_17271, _active_17315, _active_17317, _remaining_17287, _condition_17296, __bucket_17286_local_20399, __start_17267_local_20402, __delta_17266_local_20405, __remaining_17287_local_20408, finch_size(D, 0), finch_size(D, 1))
                    __bucket_17286_local_20399 = glam_release!(__bucket_17286_local_20399, glam_args)
                    __delta_17266_local_20405 = glam_release!(__delta_17266_local_20405, glam_args)
                    __remaining_17287_local_20408 = glam_release!(__remaining_17287_local_20408, glam_args)
                    __start_17267_local_20402 = glam_release!(__start_17267_local_20402, glam_args)
                    _D_reached_heavy_17293 = glam_release!(_D_reached_heavy_17293, glam_args)
                    _remaining_17287 = glam_release!(_remaining_17287, glam_args)
                end
                _condition_17296 = glam_release!(_condition_17296, glam_args)
                __active_17317_in_alt_17406 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17317_in_alt_17406, D, ) = kernel_37bb64a5edad482da79b7877fdde5167(__active_17317_in_dense_17393, D, __active_17317_in_alt_17406)
                __D_bucket_17268_prev_17316 = glam_release!(__D_bucket_17268_prev_17316, glam_args)
                __active_17315_alt_17374 = glam_release!(__active_17315_alt_17374, glam_args)
                __active_17317_alt_17390 = glam_release!(__active_17317_alt_17390, glam_args)
                __active_17317_in_dense_17393 = glam_release!(__active_17317_in_dense_17393, glam_args)
                _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
                _G_H_17274 = glam_release!(_G_H_17274, glam_args)
                _G_L_17271 = glam_release!(_G_L_17271, glam_args)
                _active_17315 = glam_release!(_active_17315, glam_args)
                _active_17317 = glam_release!(_active_17317, glam_args)
                _bucket_17286 = glam_release!(_bucket_17286, glam_args)
                _delta_17266 = glam_release!(_delta_17266, glam_args)
                _start_17267 = glam_release!(_start_17267, glam_args)
                if __active_17317_in_alt_17406[]
                    __active_17317_in_alt_17406 = glam_release!(__active_17317_in_alt_17406, glam_args)
                else
                    __active_17317_in_alt_17406 = glam_release!(__active_17317_in_alt_17406, glam_args)
                end
                break
            end
            _condition_17296 = glam_release!(_condition_17296, glam_args)
            _D_bucket_17268 = glam_release!(_D_bucket_17268, glam_args)
            _G_H_17274 = glam_release!(_G_H_17274, glam_args)
            _G_L_17271 = glam_release!(_G_L_17271, glam_args)
            _bucket_17286 = glam_release!(_bucket_17286, glam_args)
            _delta_17266 = glam_release!(_delta_17266, glam_args)
            _start_17267 = glam_release!(_start_17267, glam_args)
        end
    else
        _condition_17299 = glam_release!(_condition_17299, glam_args)
        _init_arg_17310 = glam_size(D, 0)
        _init_arg_17311 = glam_size(D, 1)
        _changed_17308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_17308, _init_arg_17310, _init_arg_17311, D, G, ) = kernel_c23d643d33ce4488b431b5299518a7bc(_init_arg_17310, _init_arg_17311, D, G, _changed_17308)
        while _changed_17308[]
            _changed_17308 = glam_release!(_changed_17308, glam_args)
            _D_prev_17318 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_17318, _init_arg_17310, _init_arg_17311, D, G, ) = kernel_8303744de9824b96878ecb29c64d237d(D, _init_arg_17310, _init_arg_17311, G, _D_prev_17318, finch_size(D, 0), finch_size(D, 1))
            _active_17319 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17310[]) * Int(_init_arg_17311[]))), Int(_init_arg_17311[])), Int(_init_arg_17310[])))
            _init_arg_17310 = glam_release!(_init_arg_17310, glam_args)
            _init_arg_17311 = glam_release!(_init_arg_17311, glam_args)
            __active_17319_nnz_count_17411 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_17319_nnz_count_17411 = glam_release!(__active_17319_nnz_count_17411, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_17308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_17308_local_20472 = Finch.Scalar{false, Bool}(false)
            (_D_prev_17318, _active_17319, _changed_17308, D, G, ) = kernel_d6c370c0cc4d4b15858b06f6133ca2ad(D, G, _D_prev_17318, _active_17319, D_new, _changed_17308, __changed_17308_local_20472, finch_size(D, 0), finch_size(D, 1))
            __changed_17308_local_20472 = glam_release!(__changed_17308_local_20472, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_17408 = glam_size(_active_17319, 0)
            _init_arg_17409 = glam_size(_active_17319, 1)
            __active_17319_alt_17407 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_17408[]) * Int(_init_arg_17409[]))), Int(_init_arg_17409[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17408[]) + 1)), zeros(Bool, Int(_init_arg_17408[]) * Int(_init_arg_17409[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17408[])))
            _init_arg_17408 = glam_release!(_init_arg_17408, glam_args)
            _init_arg_17409 = glam_release!(_init_arg_17409, glam_args)
            __active_17319_in_dense_17410 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_17319_alt_17407, __active_17319_in_dense_17410, _D_prev_17318, _active_17319, _changed_17308, D, G, ) = kernel_b7f9bddca3a442d885cc3fbdfa42b05e(__active_17319_alt_17407, _D_prev_17318, _active_17319, _changed_17308, D, G, __active_17319_in_dense_17410)
            while _changed_17308[]
                _changed_17308 = glam_release!(_changed_17308, glam_args)
                __active_17319_size_17413 = glam_size(_active_17319, 0)
                __active_17319_in_dense_17410 = glam_release!(__active_17319_in_dense_17410, glam_args)
                __active_17319_size_17414 = glam_size(_active_17319, 1)
                ___active_17319_alt_17407_size_17415 = glam_size(__active_17319_alt_17407, 0)
                ___active_17319_alt_17407_size_17416 = glam_size(__active_17319_alt_17407, 1)
                __active_17319_est_17417 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                __active_17319_use_dense_17412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17319_alt_17407, __active_17319_use_dense_17412, _D_prev_17318, _active_17319, D, G, ) = kernel_d1f125dd6a794ef997e4b55d3c98d3e4(___active_17319_alt_17407_size_17415, ___active_17319_alt_17407_size_17416, __active_17319_size_17413, __active_17319_size_17414, __active_17319_alt_17407, _D_prev_17318, _active_17319, D, G, __active_17319_est_17417, __active_17319_use_dense_17412)
                ___active_17319_alt_17407_size_17415 = glam_release!(___active_17319_alt_17407_size_17415, glam_args)
                ___active_17319_alt_17407_size_17416 = glam_release!(___active_17319_alt_17407_size_17416, glam_args)
                __active_17319_est_17417 = glam_release!(__active_17319_est_17417, glam_args)
                __active_17319_size_17413 = glam_release!(__active_17319_size_17413, glam_args)
                __active_17319_size_17414 = glam_release!(__active_17319_size_17414, glam_args)
                if __active_17319_use_dense_17412[]
                    _active_17319 = glam_release!(_active_17319, glam_args)
                    _active_17319 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_17318, 0), finch_size(_D_prev_17318, 1), ))
                    __active_17319_nnz_count_17411 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_17319_nnz_count_17411_local_20563 = Finch.Scalar{0, Int64}(0)
                    (__active_17319_alt_17407, _D_prev_17318, _active_17319, D, G, __active_17319_nnz_count_17411, ) = kernel_bf6337fbc13d44b285f23a4899cecb62(_D_prev_17318, D, __active_17319_alt_17407, G, _active_17319, __active_17319_nnz_count_17411, ___active_17319_nnz_count_17411_local_20563, finch_size(_D_prev_17318, 0), finch_size(_D_prev_17318, 1))
                    ___active_17319_nnz_count_17411_local_20563 = glam_release!(___active_17319_nnz_count_17411_local_20563, glam_args)
                    __active_17319_use_dense_17412 = glam_release!(__active_17319_use_dense_17412, glam_args)
                    __active_17319_stored_17418 = glam_nnz(_active_17319, __active_17319_nnz_count_17411, 0)
                    __active_17319_stored_17419 = glam_nnz(_active_17319, __active_17319_nnz_count_17411, 1)
                    __active_17319_nnz_count_17411 = glam_release!(__active_17319_nnz_count_17411, glam_args)
                    __active_17319_size_17420 = glam_size(_active_17319, 0)
                    __active_17319_size_17421 = glam_size(_active_17319, 1)
                    __active_17319_use_dense_17412 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_17319_to_sparse_17422 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17319_alt_17407, __active_17319_to_sparse_17422, __active_17319_use_dense_17412, _D_prev_17318, _active_17319, D, G, ) = kernel_b6539c3af2cb4b7cb9296acd09dd3a8f(__active_17319_stored_17418, __active_17319_stored_17419, __active_17319_size_17420, __active_17319_size_17421, __active_17319_alt_17407, _D_prev_17318, _active_17319, D, G, __active_17319_use_dense_17412, __active_17319_to_sparse_17422)
                    __active_17319_size_17420 = glam_release!(__active_17319_size_17420, glam_args)
                    __active_17319_size_17421 = glam_release!(__active_17319_size_17421, glam_args)
                    __active_17319_stored_17418 = glam_release!(__active_17319_stored_17418, glam_args)
                    __active_17319_stored_17419 = glam_release!(__active_17319_stored_17419, glam_args)
                    if __active_17319_to_sparse_17422[]
                        __active_17319_to_sparse_17422 = glam_release!(__active_17319_to_sparse_17422, glam_args)
                        __active_17319_alt_17407 = glam_release!(__active_17319_alt_17407, glam_args)
                        __active_17319_alt_17407 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_17319, 0), finch_size(_active_17319, 1), ))
                        (__active_17319_alt_17407, __active_17319_use_dense_17412, _D_prev_17318, _active_17319, D, G, ) = kernel_ef0df21d0ce64d2a99308084b733a6b9(_active_17319, __active_17319_use_dense_17412, _D_prev_17318, D, G, __active_17319_alt_17407, finch_size(_active_17319, 0), finch_size(_active_17319, 1))
                    else
                        __active_17319_to_sparse_17422 = glam_release!(__active_17319_to_sparse_17422, glam_args)
                    end
                else
                    __active_17319_alt_17407 = glam_release!(__active_17319_alt_17407, glam_args)
                    __active_17319_alt_17407 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_prev_17318, 0), finch_size(_D_prev_17318, 1), ))
                    (__active_17319_alt_17407, __active_17319_use_dense_17412, _D_prev_17318, _active_17319, D, G, ) = kernel_00053b9c6eec4792a0c920f31179c1de(_D_prev_17318, D, __active_17319_use_dense_17412, _active_17319, G, __active_17319_alt_17407, finch_size(_D_prev_17318, 0), finch_size(_D_prev_17318, 1))
                end
                __active_17319_in_dense_17410 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17319_alt_17407, __active_17319_in_dense_17410, __active_17319_use_dense_17412, _D_prev_17318, _active_17319, D, G, ) = kernel_065623f60b92423dbf502d0ccaf083a8(__active_17319_use_dense_17412, __active_17319_alt_17407, _D_prev_17318, _active_17319, D, G, __active_17319_in_dense_17410)
                if __active_17319_use_dense_17412[]
                    __active_17319_use_dense_17412 = glam_release!(__active_17319_use_dense_17412, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_17319, 0), finch_size(G, 1), ))
                    (__active_17319_alt_17407, __active_17319_in_dense_17410, _D_prev_17318, _active_17319, D, D_new, G, ) = kernel_fb57ec3cafaa4d88b813b43aa90d979a(_active_17319, D, _D_prev_17318, G, __active_17319_alt_17407, __active_17319_in_dense_17410, D_new, finch_size(_active_17319, 0), finch_size(_active_17319, 1), finch_size(G, 1))
                else
                    __active_17319_use_dense_17412 = glam_release!(__active_17319_use_dense_17412, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17319_alt_17407, 0), finch_size(G, 1), ))
                    (__active_17319_alt_17407, __active_17319_in_dense_17410, _D_prev_17318, _active_17319, D, D_new, G, ) = kernel_dc4c599aeb094a5391284a4934a63027(__active_17319_alt_17407, D, _D_prev_17318, G, __active_17319_in_dense_17410, _active_17319, D_new, finch_size(__active_17319_alt_17407, 0), finch_size(__active_17319_alt_17407, 1), finch_size(G, 1))
                end
                _changed_17308 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_17308_local_20764 = Finch.Scalar{false, Bool}(false)
                (__active_17319_alt_17407, __active_17319_in_dense_17410, _D_prev_17318, _active_17319, _changed_17308, D, G, ) = kernel_86148e7a005b49daadac64440876808c(D, D_new, _D_prev_17318, __active_17319_alt_17407, __active_17319_in_dense_17410, _active_17319, G, _changed_17308, __changed_17308_local_20764, finch_size(D, 0), finch_size(D, 1))
                __changed_17308_local_20764 = glam_release!(__changed_17308_local_20764, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_17308 = glam_release!(_changed_17308, glam_args)
            __active_17319_in_alt_17423 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_17319_in_alt_17423, D, ) = kernel_37bb64a5edad482da79b7877fdde5167(__active_17319_in_dense_17410, D, __active_17319_in_alt_17423)
            __active_17319_alt_17407 = glam_release!(__active_17319_alt_17407, glam_args)
            __active_17319_in_dense_17410 = glam_release!(__active_17319_in_dense_17410, glam_args)
            _D_prev_17318 = glam_release!(_D_prev_17318, glam_args)
            _active_17319 = glam_release!(_active_17319, glam_args)
            if __active_17319_in_alt_17423[]
                __active_17319_in_alt_17423 = glam_release!(__active_17319_in_alt_17423, glam_args)
            else
                __active_17319_in_alt_17423 = glam_release!(__active_17319_in_alt_17423, glam_args)
            end
            break
        end
        _changed_17308 = glam_release!(_changed_17308, glam_args)
        _init_arg_17310 = glam_release!(_init_arg_17310, glam_args)
        _init_arg_17311 = glam_release!(_init_arg_17311, glam_args)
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
