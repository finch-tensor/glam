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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17467 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17468 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#17467_local#17613 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#17468, D, G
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
    Finch.@finch_kernel function kernel_419c3ca374ac4cbaafb61ce4ac4f5430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#17436_local#17630 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#17435, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_c3ea4baaf27a49539c287d041aae912b(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#17446 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#17466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17435_local#17655 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#17446_local#17658 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#17437, #condition#17466, #delta#17435, #start#17436, D, G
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
    Finch.@finch_kernel function kernel_988e36355fee489eb7d8cab2d763943d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17448 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17454 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17437, #bucket#17447, #condition#17454, #delta#17435, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3377f4bc555d4373ba526cf2d94e26fe(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17469 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17482_alt#17509, #active#17482, #bucket#17447, #changed#17469, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_d8191062faa643a79cb613f209a0657e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17451 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17469 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17449_local#17801 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17450_local#17804 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17469_local#17807 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_in_dense#17512, #active#17482, #bucket#17447, #changed#17469, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_8672bbe981cd46b38ee590c9b4f12c6f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17449_local#17892 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17450_local#17895 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_a61bdf4b73e44a258678cc4d7741c06b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#17437_stored#17517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_stored#17518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_size#17515 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17482_size#17516 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_est#17519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_use_dense#17514 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_use_dense#17514, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3c3200f5081d4aab8945dbd6238cd017(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_nnz_count#17513 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17482_nnz_count#17513_local#18016 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G, ##active#17482_nnz_count#17513
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_ed0f6dd4fc9e4c6b983a46b680790782(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        v13 .= 0
        for v28 = 1:v14
            for v29 = 1:v15
                let v30 = v1[v29,v28]
                    let v31 = v0[v29,v28]
                        v11[v29,v28] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v31,v30),v30,Inf)
                        v13[] += !isequal(ifelse(!isequal(v31,v30),v30,Inf),Inf)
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
# arguments: ##active#17482_stored#17520 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_stored#17521 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_size#17522 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17482_size#17523 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_use_dense#17514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17482_to_sparse#17524 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_to_sparse#17524, ##active#17482_use_dense#17514, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bc9969ad0a484d42abb2769755315a9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v17,v16,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 10
# arguments: #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_use_dense#17514 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_use_dense#17514, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_8e6db205abd3443faa13e158fd741bd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        v12[v28,v27] <<Finch.initwrite(Inf)>>= v29
                    end
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_use_dense#17514 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_use_dense#17514, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_680cb644c3b1463f96794d1ac4e00205(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v1[v28,v27]
                    let v30 = v0[v28,v27]
                        if !isequal(ifelse(!isequal(v30,v29),v29,Inf),Inf)
                            v12[v28,v27] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v30,v29),v29,Inf)
                        end
                    end
                end
            end
        end
        return v0,v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#17482_use_dense#17514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_in_dense#17512, ##active#17482_use_dense#17514, #D_bucket#17437, #D_prev#17470, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79de9014a6744baf805475424c8db0ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v13,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17451 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_in_dense#17512, #D_prev#17470, #D_reached#17451, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_c153645ece2048b6bf7dbab9a8ca4a62(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v2[v31,v30] := v1[v31,v30]
                    end
                    if !isequal(v32,Inf)
                        for v33 = 1:v21
                            let v34 = v3[v33,v31]
                                if !isequal((v32 + v34),Inf)
                                    v13[v33,v30] <<min>>= (v32 + v34)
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
# arguments: ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17451 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_in_dense#17512, #D_prev#17470, #D_reached#17451, #active#17482, #bucket#17447, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_21b681e07ca545819ba734b14e568acd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v2[v31,v30] := v1[v31,v30]
                    end
                    if !isequal(v32,Inf)
                        for v33 = 1:v21
                            let v34 = v3[v33,v31]
                                if !isequal((v32 + v34),Inf)
                                    v13[v33,v30] <<min>>= (v32 + v34)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17451 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17470 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17481 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17469 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17469_local#18339 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17481, ##active#17482_alt#17509, ##active#17482_in_dense#17512, #active#17482, #bucket#17447, #changed#17469, #delta#17435, #hi#17450, #lo#17449, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_3d09223c96344376aaece7c40c21b28f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#17482_in_dense#17512 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_in_alt#17525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17482_alt#17509, ##active#17482_in_alt#17525, #active#17482, #bucket#17447, #delta#17435, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c4ab0d047c574a54be86e8ae62611319(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17482_nnz_count#17513 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17482_nnz_count#17513_local#18368 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17482_alt#17509, #active#17482, #bucket#17447, #delta#17435, #start#17436, D, G, ##active#17482_nnz_count#17513
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_c794d9b78e644281a8bd2869a4ce7f1d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6 .= Inf
        v8 .= 0
        for v17 = 1:v9
            for v18 = 1:v10
                let v19 = v0[v18,v17]
                    v6[v18,v17] <<Finch.initwrite(Inf)>>= v19
                    v8[] += !isequal(v19,Inf)
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v0,v6,v1,v2,v3,v4,v5,v7
    end
end)

# block kernel 18
# arguments: #bucket#17447 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17482_alt#17509 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#17482 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#17448 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17454 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17447_local#17838 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17436_local#17841 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17435_local#17844 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17448_local#17847 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17482_alt#17509, #active#17482, #bucket#17447, #condition#17454, #delta#17435, #start#17436, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_4a0b78623ce842a4838c76b73e1efc06(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#17456 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#17435_local#17717 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#17437, #G_H#17443, #G_L#17440, #bucket#17455, #condition#17465, #delta#17435, #start#17436, D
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
    Finch.@finch_kernel function kernel_e3264a69a73d456f892b57441fcb1e5f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#17437, #G_H#17443, #G_L#17440, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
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
    Finch.@finch_kernel function kernel_6568354ae369430ab200083cf86c14f0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17457_local#18433 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17458_local#18436 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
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
    Finch.@finch_kernel function kernel_7ec8a3e653c04393a04a1f9a422231f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#17497 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17498 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #bucket#17455, #delta#17435, #hi#17458, #init_arg#17497, #init_arg#17498, #lo#17457, #start#17436, D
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
    Finch.@finch_kernel function kernel_1af87d0a76444bcfa0af3048058fc740(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17473_local#18530 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17483, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_5b1beeb11ce847f8a6dc038b5203c98d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_in_dense#17529, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_df02e086bd5642d694b9b11f947ca4f7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17457_local#18621 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17458_local#18624 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_a75ac451b1e5408e8535d7dcc69f9312(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##D_bucket#17437_stored#17534 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_stored#17535 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_size#17532 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17484_size#17533 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_est#17536 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_use_dense#17531 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_use_dense#17531, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4ed53fd6bbc84ba2b6d1ed1c6a8ec792(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 27
# arguments: ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_nnz_count#17530 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17484_nnz_count#17530_local#18753 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D, ##active#17484_nnz_count#17530
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_09c96f0ad13e40ba9f8fb8b5d37a4848(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v12 .= Inf
        v14 .= 0
        for v31 = 1:v15
            for v32 = 1:v16
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v34,v33),v33,Inf)
                        v14[] += !isequal(ifelse(!isequal(v34,v33),v33,Inf),Inf)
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
# arguments: ##active#17484_stored#17537 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_stored#17538 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_size#17539 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17484_size#17540 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17531 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17484_to_sparse#17541 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_to_sparse#17541, ##active#17484_use_dense#17531, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e5ea1ee7f947400f88177112e9af9ca2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v4,v5,v18,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 29
# arguments: #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17531 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_use_dense#17531, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_8ac05537ca30405992c9360f7412056a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v0[v31,v30]
                    if !isequal(v32,Inf)
                        v13[v31,v30] <<Finch.initwrite(Inf)>>= v32
                    end
                end
            end
        end
        return v1,v13,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17531 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_use_dense#17531, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_a7ce5dc97ad24bfcbb8cfc789e7783e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= Inf
        for v30 = 1:v14
            for v31 = 1:v15
                let v32 = v1[v31,v30]
                    let v33 = v0[v31,v30]
                        if !isequal(ifelse(!isequal(v33,v32),v32,Inf),Inf)
                            v13[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v33,v32),v32,Inf)
                        end
                    end
                end
            end
        end
        return v0,v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#17484_use_dense#17531 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_in_dense#17529, ##active#17484_use_dense#17531, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c92595f8fa9f458da38bf4ed692c02d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_in_dense#17529, #D_bucket#17437, #D_prev#17474, #D_reached#17459, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
    Finch.@finch_kernel function kernel_7c33ff0462ce4c69a8cf6c4fb08ad1a0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        v2[v34,v33] := v1[v34,v33]
                    end
                    if !isequal(v35,Inf)
                        for v36 = 1:v22
                            let v37 = v3[v36,v34]
                                if !isequal((v35 + v37),Inf)
                                    v14[v36,v33] <<min>>= (v35 + v37)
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
# arguments: ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_in_dense#17529, #D_bucket#17437, #D_prev#17474, #D_reached#17459, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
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
        v22 = 1
    Finch.@finch_kernel function kernel_1e5b916b64c74cf283a435221ba6afa5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v22)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        v2[v34,v33] := v1[v34,v33]
                    end
                    if !isequal(v35,Inf)
                        for v36 = 1:v22
                            let v37 = v3[v36,v34]
                                if !isequal((v35 + v37),Inf)
                                    v14[v36,v33] <<min>>= (v35 + v37)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17526 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17473_local#19108 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17483, ##active#17484_alt#17526, ##active#17484_in_dense#17529, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_a0de5ad69dc74fe69c08afeba8ed4dfa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#17484_in_dense#17529 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_alt#17542 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17484_in_alt#17542, #D_bucket#17437, #G_H#17443, #G_L#17440, #bucket#17455, #delta#17435, #start#17436, D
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
    Finch.@finch_kernel function kernel_7a665369d8734951aaaf23abffdab1db(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#17501 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17502 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17485, #D_bucket#17437, #G_H#17443, #G_L#17440, #bucket#17455, #delta#17435, #init_arg#17501, #init_arg#17502, #start#17436, D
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
    Finch.@finch_kernel function kernel_cfb0ef7d73ac4e20b0a40860b283fa91(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#17501 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17502 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#17462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#17456 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17455_local#19192 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17436_local#19195 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17435_local#19198 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17456_local#19201 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17485, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17486, #bucket#17455, #condition#17465, #delta#17435, #init_arg#17501, #init_arg#17502, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_b6cff0f201da413ea0fbb1234a53b776(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17465 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17486_alt#17559, ##active#17486_in_dense#17562, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #condition#17465, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a05306cf8f3c44c0a968e45fca158be6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b2f36a195d784353b1e24df8337e6d94(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#17457_local#19377 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17458_local#19380 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#17473_local#19383 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_dense#17546, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_783827bbb45c472983ca4d53ba809bd9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#17457_local#19444 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#17458_local#19447 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_7e1b1608cb8a4aeea44accd5d38e9185(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##D_bucket#17437_stored#17550 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_stored#17551 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_size#17548 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17484_size#17549 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_est#17552 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_use_dense#17547 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_use_dense#17547, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7896a69234b444d4902fe5e7cab9c93d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v21,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 43
# arguments: ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_nnz_count#17530 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17484_nnz_count#17530_local#19620 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D, ##active#17484_nnz_count#17530
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_86a67c5d079b44cd8a339cd81d717e11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v15 .= Inf
        v17 .= 0
        for v40 = 1:v18
            for v41 = 1:v19
                let v42 = v1[v41,v40]
                    let v43 = v0[v41,v40]
                        v15[v41,v40] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v43,v42),v42,Inf)
                        v17[] += !isequal(ifelse(!isequal(v43,v42),v42,Inf),Inf)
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
# arguments: ##active#17484_stored#17553 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_stored#17554 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17484_size#17555 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17484_size#17556 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17484_to_sparse#17557 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_to_sparse#17557, ##active#17484_use_dense#17547, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f8013350e09842eda6f771815ca7f204(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= !(v20[])
        return v4,v5,v6,v21,v20,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 45
# arguments: #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_use_dense#17547, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4bb8aa77fc3f47a38e838722bd16876d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v0[v40,v39]
                    if !isequal(v41,Inf)
                        v16[v40,v39] <<Finch.initwrite(Inf)>>= v41
                    end
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_use_dense#17547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_use_dense#17547, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9c701166228e4a828573db053bef9d04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v39 = 1:v17
            for v40 = 1:v18
                let v41 = v1[v40,v39]
                    let v42 = v0[v40,v39]
                        if !isequal(ifelse(!isequal(v42,v41),v41,Inf),Inf)
                            v16[v40,v39] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v42,v41),v41,Inf)
                        end
                    end
                end
            end
        end
        return v0,v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#17484_use_dense#17547 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_dense#17546, ##active#17484_use_dense#17547, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1bb0bea8b284a9a9386779d626a7526(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_dense#17546, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #D_reached#17459, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_74fdec62a62b4607863bcf4adfcedbcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        v2[v43,v42] := v1[v43,v42]
                    end
                    if !isequal(v44,Inf)
                        for v45 = 1:v25
                            let v46 = v3[v45,v43]
                                if !isequal((v44 + v46),Inf)
                                    v17[v45,v42] <<min>>= (v44 + v46)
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
# arguments: ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_dense#17546, ##active#17486_alt#17559, #D_bucket#17437, #D_prev#17474, #D_reached#17459, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
    Finch.@finch_kernel function kernel_b4da985e02e0413f876a857061cd80d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v25)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        v2[v43,v42] := v1[v43,v42]
                    end
                    if !isequal(v44,Inf)
                        for v45 = 1:v25
                            let v46 = v3[v45,v43]
                                if !isequal((v44 + v46),Inf)
                                    v17[v45,v42] <<min>>= (v44 + v46)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#17459 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17474 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17483 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#17458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#17457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#17473 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17473_local#20059 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#17437_prev#17483, ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_dense#17546, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #changed#17473, #delta#17435, #hi#17458, #lo#17457, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_696c7ed119ec46fc922ec2fea500d56b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#17484_in_dense#17546 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_in_alt#17558 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17484_in_alt#17558, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_58c4060f496343fcb78bee8241ebf143(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_nnz_count#17530 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17484_nnz_count#17530_local#20108 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D, ##active#17484_nnz_count#17530
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_dd2e8191a8d64b51ac8efac7290ae873(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                let v34 = v0[v33,v32]
                    v11[v33,v32] <<Finch.initwrite(Inf)>>= v34
                    v13[] += !isequal(v34,Inf)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 53
# arguments: ##D_bucket#17437_stored#17567 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_stored#17568 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17486_size#17565 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17486_size#17566 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_est#17569 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17486_use_dense#17564 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_use_dense#17564, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5a556658dfe8477088537574ea323def(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_nnz_count#17563 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17486_nnz_count#17563_local#20211 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D, ##active#17486_nnz_count#17563
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_2b048302f00447be89caee89f609d33c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v11 .= Inf
        v13 .= 0
        for v32 = 1:v14
            for v33 = 1:v15
                let v34 = v1[v33,v32]
                    let v35 = v0[v33,v32]
                        v11[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v35,v34),v34,Inf)
                        v13[] += !isequal(ifelse(!isequal(v35,v34),v34,Inf),Inf)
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
# arguments: ##active#17486_stored#17570 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17486_stored#17571 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17486_size#17572 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17486_size#17573 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_use_dense#17564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17486_to_sparse#17574 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_to_sparse#17574, ##active#17486_use_dense#17564, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_94367022db1848dd9d6cfab865cf9a87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v5,v6,v17,v16,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 56
# arguments: #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_use_dense#17564 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_use_dense#17564, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_a40407239ca245a483fae03c9675bdaf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v31 = 1:v13
            for v32 = 1:v14
                let v33 = v0[v32,v31]
                    if !isequal(v33,Inf)
                        v12[v32,v31] <<Finch.initwrite(Inf)>>= v33
                    end
                end
            end
        end
        return v1,v2,v12,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_use_dense#17564 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_use_dense#17564, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_49e6593ca6034bfaa92583ab6197aaa9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        for v31 = 1:v13
            for v32 = 1:v14
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(ifelse(!isequal(v34,v33),v33,Inf),Inf)
                            v12[v32,v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v34,v33),v33,Inf)
                        end
                    end
                end
            end
        end
        return v0,v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#17486_use_dense#17564 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_in_dense#17562, ##active#17486_use_dense#17564, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e10a8615fe5d4d8792356ac01869bd82(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 59
# arguments: #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_in_dense#17562, #D_bucket#17437, #D_reached_heavy#17462, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_56b3edcc984a483fb82acdb8385c427b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v0[v35,v34]
                    if !isequal(v36,Inf)
                        v2[v35,v34] := v1[v35,v34]
                    end
                    if !isequal(v36,Inf)
                        for v37 = 1:v21
                            let v38 = v3[v37,v35]
                                if !isequal((v36 + v38),Inf)
                                    v13[v37,v34] <<min>>= (v36 + v38)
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
# arguments: ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_in_dense#17562, #D_bucket#17437, #D_reached_heavy#17462, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_7ab66096435b4c5bb0f8fc7638789d4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v21)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v0[v35,v34]
                    if !isequal(v36,Inf)
                        v2[v35,v34] := v1[v35,v34]
                    end
                    if !isequal(v36,Inf)
                        for v37 = 1:v21
                            let v38 = v3[v37,v35]
                                if !isequal((v36 + v38),Inf)
                                    v13[v37,v34] <<min>>= (v36 + v38)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#17462 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#17455 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#17436 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#17435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#17437_prev#17485 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17484_alt#17543 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_alt#17559 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#17437 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#17443 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#17440 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17484 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17486 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#17456 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#17465 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#17455_local#20568 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#17436_local#20571 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#17435_local#20574 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#17456_local#20577 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#17437_prev#17485, ##active#17484_alt#17543, ##active#17486_alt#17559, ##active#17486_in_dense#17562, #D_bucket#17437, #G_H#17443, #G_L#17440, #active#17484, #active#17486, #bucket#17455, #condition#17465, #delta#17435, #start#17436, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_ff1c53734fef427c9a226ce24953957b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#17486_in_dense#17562 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17486_in_alt#17575 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17486_in_alt#17575, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5f06a93b99f54e2f8547d62d3e2fbb52(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#17479 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17480 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17477 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#17477, #init_arg#17479, #init_arg#17480, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_20288bd67a1140acbec8fae2e026e74d(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#17479 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#17480 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#17478, #D_prev#17487, #init_arg#17479, #init_arg#17480, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_bce32328d1e9429eb662daad150e4982(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= Inf
        v5 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                let v16 = v0[v15,v14]
                    v4[v15,v14] <<Finch.initwrite(Inf)>>= v16
                    v5[v15,v14] <<Finch.initwrite(Inf)>>= v16
                end
            end
        end
        return v4,v5,v1,v2,v0,v3
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17477 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17477_local#20651 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#17487, #active#17488, #changed#17477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_90382baef44e42c884e544f1aeeb7f3c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        for v20 = 1:v8
            for v21 = 1:v9
                let v22 = v0[v21,v20]
                    if !isequal(v22,Inf)
                        for v23 = 1:v9
                            v5[v23,v20] <<min>>= (v22 + v1[v23,v21])
                        end
                    end
                end
            end
        end
        for v24 = 1:v8
            for v25 = 1:v9
                v0[v25,v24] <<min>>= v5[v25,v24]
            end
        end
        v7 .= false
        for v26 = 1:v8
            for v27 = 1:v9
                v7[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v6 .= false
        v6[] := v7[]
        return v3,v4,v6,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#17477 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17488_alt#17576, ##active#17488_in_dense#17579, #D_prev#17487, #active#17488, #changed#17477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd135c7b55d242ae8bf0e53aec863d78(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17488_alt#17576, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_1e8412bb98b442e2b450261c67f8ab8f(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v18 = 1:v6
            for v19 = 1:v7
                v5[v19,v18] <<Finch.initwrite(Inf)>>= v0[v19,v18]
            end
        end
        return v1,v5,v2,v3,v0,v4
    end
end)

# block kernel 68
# arguments: #D_stored#17584 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#17585 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17488_size#17582 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17488_size#17583 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_est#17586 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17488_use_dense#17581 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17488_alt#17576, ##active#17488_use_dense#17581, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_28ab2c7c242649d3b046cdb32737de21(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((v0[] * v1[]),(v2[] * v3[]))
        v11[] := (v10[] > (0.04 * (v2[] * v3[])))
        return v4,v11,v5,v6,v7,v8,v9
    end
end)

# block kernel 69
# arguments: #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_nnz_count#17580 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#17488_nnz_count#17580_local#20776 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#17488_alt#17576, #D_prev#17478, #D_prev#17487, #active#17488, D, G, ##active#17488_nnz_count#17580
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_56516c3beba14a51a691f366e8df07af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v5 .= Inf
        v7 .= 0
        for v20 = 1:v8
            for v21 = 1:v9
                let v22 = v1[v21,v20]
                    let v23 = v0[v21,v20]
                        v5[v21,v20] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v23,v22),v22,Inf)
                        v7[] += !isequal(ifelse(!isequal(v23,v22),v22,Inf),Inf)
                    end
                end
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v2,v3,v0,v5,v1,v4,v6
    end
end)

# block kernel 70
# arguments: ##active#17488_stored#17587 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17488_stored#17588 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#17488_size#17589 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17488_size#17590 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_use_dense#17581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17488_to_sparse#17591 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17488_alt#17576, ##active#17488_to_sparse#17591, ##active#17488_use_dense#17581, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cffb7ac638e84f2e9370343b797f6887(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v4,v11,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 71
# arguments: #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_use_dense#17581 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17488_alt#17576, ##active#17488_use_dense#17581, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_b695b37601494e6b8eda88070fcd75a7(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= v21
                    end
                end
            end
        end
        return v6,v1,v2,v3,v0,v4,v5
    end
end)

# block kernel 72
# arguments: #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_use_dense#17581 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17488_alt#17576, ##active#17488_use_dense#17581, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_806102cc30e841c48c9696d53213c419(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v1[v20,v19]
                    let v22 = v0[v20,v19]
                        if !isequal(ifelse(!isequal(v22,v21),v21,Inf),Inf)
                            v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v22,v21),v21,Inf)
                        end
                    end
                end
            end
        end
        return v6,v2,v3,v0,v4,v1,v5
    end
end)

# block kernel 73
# arguments: ##active#17488_use_dense#17581 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17488_alt#17576, ##active#17488_in_dense#17579, ##active#17488_use_dense#17581, #D_prev#17478, #D_prev#17487, #active#17488, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_973cfd97a0b54ae48ed25a0b86a9c29d(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v7,v0,v2,v3,v4,v5,v6
    end
end)

# block kernel 74
# arguments: #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17488_alt#17576, ##active#17488_in_dense#17579, #D_prev#17478, #D_prev#17487, #active#17488, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_5232834805fb49468310bc4cbe7f1f11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v7 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,Inf)
                        v2[v23,v22] := v1[v23,v22]
                    end
                    if !isequal(v24,Inf)
                        for v25 = 1:v15
                            v7[v25,v22] <<min>>= (v24 + v3[v25,v23])
                        end
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 75
# arguments: ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#17488_alt#17576, ##active#17488_in_dense#17579, #D_prev#17478, #D_prev#17487, #active#17488, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = 1
        v9 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_d1061203976f486a99830f97e79be6a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v15)
        v7 .= Inf
        for v22 = 1:v8
            for v23 = 1:v9
                let v24 = v0[v23,v22]
                    if !isequal(v24,Inf)
                        v2[v23,v22] := v1[v23,v22]
                    end
                    if !isequal(v24,Inf)
                        for v25 = 1:v15
                            v7[v25,v22] <<min>>= (v24 + v3[v25,v23])
                        end
                    end
                end
            end
        end
        return v0,v4,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 76
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#17478 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_alt#17576 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#17487 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#17488 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#17477 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#17477_local#21005 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#17488_alt#17576, ##active#17488_in_dense#17579, #D_prev#17487, #active#17488, #changed#17477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_74e1b19f51844319a327cd171cf5b27e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        v9 .= false
        for v26 = 1:v10
            for v27 = 1:v11
                v9[] |= !isequal(v0[v27,v26],v2[v27,v26])
            end
        end
        v8 .= false
        v8[] := v9[]
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

# block kernel 77
# arguments: ##active#17488_in_dense#17579 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#17488_in_alt#17592 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#17488_in_alt#17592, D
# reuses kernel_5f06a93b99f54e2f8547d62d3e2fbb52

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
    local D, _ok_17467, _condition_17468, __ok_17467_local_17613, _delta_17435, _start_17436, __start_17436_local_17630, _init_arg_17438, _init_arg_17439, _D_bucket_17437, _ok_17446, _condition_17466, __delta_17435_local_17655, __ok_17446_local_17658, _bucket_17447, _remaining_17448, _condition_17454, _init_arg_17489, _init_arg_17490, _active_17482, __active_17482_nnz_count_17513, _init_arg_17510, _init_arg_17511, __active_17482_alt_17509, _lo_17449, _hi_17450, _changed_17469, _D_prev_17470, _D_reached_17451, __active_17482_in_dense_17512, __lo_17449_local_17801, __hi_17450_local_17804, __changed_17469_local_17807, __D_bucket_17437_prev_17481, __lo_17449_local_17892, __hi_17450_local_17895, __active_17482_size_17515, __active_17482_size_17516, __D_bucket_17437_stored_17517, __D_bucket_17437_stored_17518, __active_17482_est_17519, __active_17482_use_dense_17514, ___active_17482_nnz_count_17513_local_18016, __active_17482_stored_17520, __active_17482_stored_17521, __active_17482_size_17522, __active_17482_size_17523, __active_17482_to_sparse_17524, __changed_17469_local_18339, __active_17482_in_alt_17525, ___active_17482_nnz_count_17513_local_18368, __bucket_17447_local_17838, __start_17436_local_17841, __delta_17435_local_17844, __remaining_17448_local_17847, _G_L_17440, _G_H_17443, _bucket_17455, _remaining_17456, _condition_17465, __delta_17435_local_17717, _lo_17457, _hi_17458, _changed_17473, _D_prev_17474, __lo_17457_local_18433, __hi_17458_local_18436, _init_arg_17497, _init_arg_17498, __D_bucket_17437_prev_17483, _active_17484, __active_17484_nnz_count_17530, _D_reached_17459, __changed_17473_local_18530, _init_arg_17527, _init_arg_17528, __active_17484_alt_17526, __active_17484_in_dense_17529, __lo_17457_local_18621, __hi_17458_local_18624, __active_17484_size_17532, __active_17484_size_17533, __D_bucket_17437_stored_17534, __D_bucket_17437_stored_17535, __active_17484_est_17536, __active_17484_use_dense_17531, ___active_17484_nnz_count_17530_local_18753, __active_17484_stored_17537, __active_17484_stored_17538, __active_17484_size_17539, __active_17484_size_17540, __active_17484_to_sparse_17541, __changed_17473_local_19108, __active_17484_in_alt_17542, _init_arg_17501, _init_arg_17502, __D_bucket_17437_prev_17485, _active_17486, __active_17486_nnz_count_17563, _D_reached_heavy_17462, __bucket_17455_local_19192, __start_17436_local_19195, __delta_17435_local_19198, __remaining_17456_local_19201, _init_arg_17560, _init_arg_17561, __active_17486_alt_17559, __active_17486_in_dense_17562, _init_arg_17544, _init_arg_17545, __active_17484_alt_17543, __active_17484_in_dense_17546, __lo_17457_local_19377, __hi_17458_local_19380, __changed_17473_local_19383, __lo_17457_local_19444, __hi_17458_local_19447, __active_17484_size_17548, __active_17484_size_17549, __D_bucket_17437_stored_17550, __D_bucket_17437_stored_17551, __active_17484_est_17552, __active_17484_use_dense_17547, ___active_17484_nnz_count_17530_local_19620, __active_17484_stored_17553, __active_17484_stored_17554, __active_17484_size_17555, __active_17484_size_17556, __active_17484_to_sparse_17557, __changed_17473_local_20059, __active_17484_in_alt_17558, ___active_17484_nnz_count_17530_local_20108, __active_17486_size_17565, __active_17486_size_17566, __D_bucket_17437_stored_17567, __D_bucket_17437_stored_17568, __active_17486_est_17569, __active_17486_use_dense_17564, ___active_17486_nnz_count_17563_local_20211, __active_17486_stored_17570, __active_17486_stored_17571, __active_17486_size_17572, __active_17486_size_17573, __active_17486_to_sparse_17574, __bucket_17455_local_20568, __start_17436_local_20571, __delta_17435_local_20574, __remaining_17456_local_20577, __active_17486_in_alt_17575, _init_arg_17479, _init_arg_17480, _changed_17477, _D_prev_17478, _D_prev_17487, _active_17488, __active_17488_nnz_count_17580, D_new, __changed_17477_local_20651, _init_arg_17577, _init_arg_17578, __active_17488_alt_17576, __active_17488_in_dense_17579, __active_17488_size_17582, __active_17488_size_17583, _D_stored_17584, _D_stored_17585, __active_17488_est_17586, __active_17488_use_dense_17581, ___active_17488_nnz_count_17580_local_20776, __active_17488_stored_17587, __active_17488_stored_17588, __active_17488_size_17589, __active_17488_size_17590, __active_17488_to_sparse_17591, __changed_17477_local_21005, __active_17488_in_alt_17592
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_17467 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_17468 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_17467_local_17613 = Finch.Scalar{true, Bool}(true)
    (_condition_17468, D, G, ) = kernel_419c3ca374ac4cbaafb61ce4ac4f5430(S, G, D, _ok_17467, _condition_17468, __ok_17467_local_17613, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_17467_local_17613 = glam_release!(__ok_17467_local_17613, glam_args)
    _ok_17467 = glam_release!(_ok_17467, glam_args)
    if _condition_17468[]
        _condition_17468 = glam_release!(_condition_17468, glam_args)
        _delta_17435 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_17436 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_17436_local_17630 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_17435, _start_17436, D, G, ) = kernel_c3ea4baaf27a49539c287d041aae912b(D, G, _delta_17435, _start_17436, __start_17436_local_17630, finch_size(D, 0), finch_size(D, 1))
        __start_17436_local_17630 = glam_release!(__start_17436_local_17630, glam_args)
        _init_arg_17438 = glam_size(D, 0)
        _init_arg_17439 = glam_size(D, 1)
        _D_bucket_17437 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17438[]) * Int(_init_arg_17439[]))), Int(_init_arg_17439[])), Int(_init_arg_17438[])))
        _init_arg_17438 = glam_release!(_init_arg_17438, glam_args)
        _init_arg_17439 = glam_release!(_init_arg_17439, glam_args)
        _ok_17446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_17466 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_17435_local_17655 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_17446_local_17658 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_17437, _condition_17466, _delta_17435, _start_17436, D, G, ) = kernel_988e36355fee489eb7d8cab2d763943d(G, _delta_17435, _D_bucket_17437, _start_17436, D, _ok_17446, _condition_17466, __delta_17435_local_17655, __ok_17446_local_17658, finch_size(G, 0), finch_size(G, 1))
        __delta_17435_local_17655 = glam_release!(__delta_17435_local_17655, glam_args)
        __ok_17446_local_17658 = glam_release!(__ok_17446_local_17658, glam_args)
        _ok_17446 = glam_release!(_ok_17446, glam_args)
        if _condition_17466[]
            _condition_17466 = glam_release!(_condition_17466, glam_args)
            _bucket_17447 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17448 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17454 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_17437, _bucket_17447, _condition_17454, _delta_17435, _start_17436, D, G, ) = kernel_3377f4bc555d4373ba526cf2d94e26fe(_D_bucket_17437, _delta_17435, _start_17436, D, G, _bucket_17447, _remaining_17448, _condition_17454)
            _remaining_17448 = glam_release!(_remaining_17448, glam_args)
            _init_arg_17489 = glam_size(_D_bucket_17437, 0)
            _init_arg_17490 = glam_size(_D_bucket_17437, 1)
            _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
            _active_17482 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17489[]) * Int(_init_arg_17490[]))), Int(_init_arg_17490[])), Int(_init_arg_17489[])))
            _init_arg_17489 = glam_release!(_init_arg_17489, glam_args)
            _init_arg_17490 = glam_release!(_init_arg_17490, glam_args)
            __active_17482_nnz_count_17513 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_17482_nnz_count_17513 = glam_release!(__active_17482_nnz_count_17513, glam_args)
            _init_arg_17510 = glam_size(_active_17482, 0)
            _init_arg_17511 = glam_size(_active_17482, 1)
            __active_17482_alt_17509 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17510[]) * Int(_init_arg_17511[]))), Int(_init_arg_17511[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17510[]) + 1)), zeros(Bool, Int(_init_arg_17510[]) * Int(_init_arg_17511[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17510[])))
            _init_arg_17510 = glam_release!(_init_arg_17510, glam_args)
            _init_arg_17511 = glam_release!(_init_arg_17511, glam_args)
            while _condition_17454[]
                _condition_17454 = glam_release!(_condition_17454, glam_args)
                _lo_17449 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17450 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17469 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17482_alt_17509, _active_17482, _bucket_17447, _changed_17469, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_d8191062faa643a79cb613f209a0657e(_start_17436, _bucket_17447, _delta_17435, __active_17482_alt_17509, _active_17482, D, G, _lo_17449, _hi_17450, _changed_17469)
                while _changed_17469[]
                    _changed_17469 = glam_release!(_changed_17469, glam_args)
                    _D_prev_17470 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_17451 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_17469 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_17482_in_dense_17512 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_17449_local_17801 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17450_local_17804 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_17469_local_17807 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, _active_17482, _bucket_17447, _changed_17469, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_8672bbe981cd46b38ee590c9b4f12c6f(D, _lo_17449, _hi_17450, G, __active_17482_alt_17509, _active_17482, _bucket_17447, _delta_17435, _start_17436, _D_prev_17470, _D_bucket_17437, _D_reached_17451, _changed_17469, __active_17482_in_dense_17512, __lo_17449_local_17801, __hi_17450_local_17804, __changed_17469_local_17807, finch_size(D, 0), finch_size(D, 1))
                    __changed_17469_local_17807 = glam_release!(__changed_17469_local_17807, glam_args)
                    __hi_17450_local_17804 = glam_release!(__hi_17450_local_17804, glam_args)
                    __lo_17449_local_17801 = glam_release!(__lo_17449_local_17801, glam_args)
                    _D_prev_17470 = glam_release!(_D_prev_17470, glam_args)
                    _D_reached_17451 = glam_release!(_D_reached_17451, glam_args)
                    while _changed_17469[]
                        _changed_17469 = glam_release!(_changed_17469, glam_args)
                        _D_prev_17470 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_17449_local_17892 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17450_local_17895 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_17437_prev_17481, __active_17482_alt_17509, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_a61bdf4b73e44a258678cc4d7741c06b(D, _lo_17449, _hi_17450, __D_bucket_17437_prev_17481, __active_17482_alt_17509, _active_17482, _bucket_17447, _delta_17435, _start_17436, G, _D_prev_17470, _D_bucket_17437, __lo_17449_local_17892, __hi_17450_local_17895, finch_size(D, 0), finch_size(D, 1))
                        __active_17482_in_dense_17512 = glam_release!(__active_17482_in_dense_17512, glam_args)
                        __hi_17450_local_17895 = glam_release!(__hi_17450_local_17895, glam_args)
                        __lo_17449_local_17892 = glam_release!(__lo_17449_local_17892, glam_args)
                        __active_17482_size_17515 = glam_size(_active_17482, 0)
                        __active_17482_size_17516 = glam_size(_active_17482, 1)
                        __D_bucket_17437_stored_17517 = glam_dimension_size(_D_bucket_17437, 0)
                        __D_bucket_17437_stored_17518 = glam_dimension_size(_D_bucket_17437, 1)
                        __active_17482_est_17519 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_17482_use_dense_17514 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_3c3200f5081d4aab8945dbd6238cd017(__D_bucket_17437_stored_17517, __D_bucket_17437_stored_17518, __active_17482_size_17515, __active_17482_size_17516, __D_bucket_17437_prev_17481, __active_17482_alt_17509, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_est_17519, __active_17482_use_dense_17514)
                        __D_bucket_17437_stored_17517 = glam_release!(__D_bucket_17437_stored_17517, glam_args)
                        __D_bucket_17437_stored_17518 = glam_release!(__D_bucket_17437_stored_17518, glam_args)
                        __active_17482_est_17519 = glam_release!(__active_17482_est_17519, glam_args)
                        __active_17482_size_17515 = glam_release!(__active_17482_size_17515, glam_args)
                        __active_17482_size_17516 = glam_release!(__active_17482_size_17516, glam_args)
                        if __active_17482_use_dense_17514[]
                            _active_17482 = glam_release!(_active_17482, glam_args)
                            _active_17482 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_17437_prev_17481, 0), finch_size(__D_bucket_17437_prev_17481, 1), ))
                            __active_17482_nnz_count_17513 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17482_nnz_count_17513_local_18016 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17437_prev_17481, __active_17482_alt_17509, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_nnz_count_17513, ) = kernel_ed0f6dd4fc9e4c6b983a46b680790782(__D_bucket_17437_prev_17481, _D_bucket_17437, __active_17482_alt_17509, _D_prev_17470, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, _active_17482, __active_17482_nnz_count_17513, ___active_17482_nnz_count_17513_local_18016, finch_size(__D_bucket_17437_prev_17481, 0), finch_size(__D_bucket_17437_prev_17481, 1))
                            ___active_17482_nnz_count_17513_local_18016 = glam_release!(___active_17482_nnz_count_17513_local_18016, glam_args)
                            __active_17482_use_dense_17514 = glam_release!(__active_17482_use_dense_17514, glam_args)
                            __active_17482_stored_17520 = glam_nnz(_active_17482, __active_17482_nnz_count_17513, 0)
                            __active_17482_stored_17521 = glam_nnz(_active_17482, __active_17482_nnz_count_17513, 1)
                            __active_17482_nnz_count_17513 = glam_release!(__active_17482_nnz_count_17513, glam_args)
                            __active_17482_size_17522 = glam_size(_active_17482, 0)
                            __active_17482_size_17523 = glam_size(_active_17482, 1)
                            __active_17482_use_dense_17514 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_17482_to_sparse_17524 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_to_sparse_17524, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_bc9969ad0a484d42abb2769755315a9e(__active_17482_stored_17520, __active_17482_stored_17521, __active_17482_size_17522, __active_17482_size_17523, __D_bucket_17437_prev_17481, __active_17482_alt_17509, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_use_dense_17514, __active_17482_to_sparse_17524)
                            __active_17482_size_17522 = glam_release!(__active_17482_size_17522, glam_args)
                            __active_17482_size_17523 = glam_release!(__active_17482_size_17523, glam_args)
                            __active_17482_stored_17520 = glam_release!(__active_17482_stored_17520, glam_args)
                            __active_17482_stored_17521 = glam_release!(__active_17482_stored_17521, glam_args)
                            if __active_17482_to_sparse_17524[]
                                __active_17482_to_sparse_17524 = glam_release!(__active_17482_to_sparse_17524, glam_args)
                                __active_17482_alt_17509 = glam_release!(__active_17482_alt_17509, glam_args)
                                __active_17482_alt_17509 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17482, 0), finch_size(_active_17482, 1), ))
                                (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_8e6db205abd3443faa13e158fd741bd1(_active_17482, __D_bucket_17437_prev_17481, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_alt_17509, finch_size(_active_17482, 0), finch_size(_active_17482, 1))
                            else
                                __active_17482_to_sparse_17524 = glam_release!(__active_17482_to_sparse_17524, glam_args)
                            end
                        else
                            __active_17482_alt_17509 = glam_release!(__active_17482_alt_17509, glam_args)
                            __active_17482_alt_17509 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_17437_prev_17481, 0), finch_size(__D_bucket_17437_prev_17481, 1), ))
                            (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_680cb644c3b1463f96794d1ac4e00205(__D_bucket_17437_prev_17481, _D_bucket_17437, __active_17482_use_dense_17514, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_alt_17509, finch_size(__D_bucket_17437_prev_17481, 0), finch_size(__D_bucket_17437_prev_17481, 1))
                        end
                        __active_17482_in_dense_17512 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, __active_17482_use_dense_17514, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_79de9014a6744baf805475424c8db0ba(__active_17482_use_dense_17514, __D_bucket_17437_prev_17481, __active_17482_alt_17509, _D_bucket_17437, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, __active_17482_in_dense_17512)
                        if __active_17482_use_dense_17514[]
                            __active_17482_use_dense_17514 = glam_release!(__active_17482_use_dense_17514, glam_args)
                            _D_reached_17451 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17482, 0), finch_size(G, 1), ))
                            (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, _D_prev_17470, _D_reached_17451, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_c153645ece2048b6bf7dbab9a8ca4a62(_active_17482, _D_bucket_17437, __D_bucket_17437_prev_17481, G, __active_17482_alt_17509, __active_17482_in_dense_17512, _D_prev_17470, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, _D_reached_17451, finch_size(_active_17482, 0), finch_size(_active_17482, 1), finch_size(G, 1))
                            _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                        else
                            __active_17482_use_dense_17514 = glam_release!(__active_17482_use_dense_17514, glam_args)
                            _D_reached_17451 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17482_alt_17509, 0), finch_size(G, 1), ))
                            (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, _D_prev_17470, _D_reached_17451, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_21b681e07ca545819ba734b14e568acd(__active_17482_alt_17509, _D_bucket_17437, __D_bucket_17437_prev_17481, G, __active_17482_in_dense_17512, _D_prev_17470, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, _D_reached_17451, finch_size(__active_17482_alt_17509, 0), finch_size(__active_17482_alt_17509, 1), finch_size(G, 1))
                            _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                        end
                        _changed_17469 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_17469_local_18339 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, _active_17482, _bucket_17447, _changed_17469, _delta_17435, _hi_17450, _lo_17449, _start_17436, D, G, ) = kernel_3d09223c96344376aaece7c40c21b28f(D, _D_reached_17451, _D_prev_17470, __D_bucket_17437_prev_17481, __active_17482_alt_17509, __active_17482_in_dense_17512, _active_17482, _bucket_17447, _delta_17435, _hi_17450, _lo_17449, _start_17436, G, _changed_17469, __changed_17469_local_18339, finch_size(D, 0), finch_size(D, 1))
                        __changed_17469_local_18339 = glam_release!(__changed_17469_local_18339, glam_args)
                        _D_prev_17470 = glam_release!(_D_prev_17470, glam_args)
                        _D_reached_17451 = glam_release!(_D_reached_17451, glam_args)
                    end
                    _changed_17469 = glam_release!(_changed_17469, glam_args)
                    __active_17482_in_alt_17525 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17482_alt_17509, __active_17482_in_alt_17525, _active_17482, _bucket_17447, _delta_17435, _start_17436, D, G, ) = kernel_c4ab0d047c574a54be86e8ae62611319(__active_17482_in_dense_17512, __active_17482_alt_17509, _active_17482, _bucket_17447, _delta_17435, _start_17436, D, G, __active_17482_in_alt_17525)
                    __D_bucket_17437_prev_17481 = glam_release!(__D_bucket_17437_prev_17481, glam_args)
                    __active_17482_in_dense_17512 = glam_release!(__active_17482_in_dense_17512, glam_args)
                    _hi_17450 = glam_release!(_hi_17450, glam_args)
                    _lo_17449 = glam_release!(_lo_17449, glam_args)
                    if __active_17482_in_alt_17525[]
                        __active_17482_in_alt_17525 = glam_release!(__active_17482_in_alt_17525, glam_args)
                        _active_17482 = glam_release!(_active_17482, glam_args)
                        _active_17482 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17482_alt_17509, 0), finch_size(__active_17482_alt_17509, 1), ))
                        __active_17482_nnz_count_17513 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_17482_nnz_count_17513_local_18368 = Finch.Scalar{0, Int64}(0)
                        (__active_17482_alt_17509, _active_17482, _bucket_17447, _delta_17435, _start_17436, D, G, __active_17482_nnz_count_17513, ) = kernel_c794d9b78e644281a8bd2869a4ce7f1d(__active_17482_alt_17509, _bucket_17447, _delta_17435, _start_17436, D, G, _active_17482, __active_17482_nnz_count_17513, ___active_17482_nnz_count_17513_local_18368, finch_size(__active_17482_alt_17509, 0), finch_size(__active_17482_alt_17509, 1))
                        ___active_17482_nnz_count_17513_local_18368 = glam_release!(___active_17482_nnz_count_17513_local_18368, glam_args)
                        __active_17482_nnz_count_17513 = glam_release!(__active_17482_nnz_count_17513, glam_args)
                    else
                        __active_17482_in_alt_17525 = glam_release!(__active_17482_in_alt_17525, glam_args)
                    end
                    break
                end
                _changed_17469 = glam_release!(_changed_17469, glam_args)
                _remaining_17448 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17454 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17447_local_17838 = Finch.Scalar{0, Int64}(0)
                __start_17436_local_17841 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17435_local_17844 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17448_local_17847 = Finch.Scalar{0, Int64}(0)
                (__active_17482_alt_17509, _active_17482, _bucket_17447, _condition_17454, _delta_17435, _start_17436, D, G, ) = kernel_4a0b78623ce842a4838c76b73e1efc06(_bucket_17447, D, _start_17436, _delta_17435, __active_17482_alt_17509, _active_17482, G, _remaining_17448, _condition_17454, __bucket_17447_local_17838, __start_17436_local_17841, __delta_17435_local_17844, __remaining_17448_local_17847, finch_size(D, 0), finch_size(D, 1))
                __bucket_17447_local_17838 = glam_release!(__bucket_17447_local_17838, glam_args)
                __delta_17435_local_17844 = glam_release!(__delta_17435_local_17844, glam_args)
                __remaining_17448_local_17847 = glam_release!(__remaining_17448_local_17847, glam_args)
                __start_17436_local_17841 = glam_release!(__start_17436_local_17841, glam_args)
                _hi_17450 = glam_release!(_hi_17450, glam_args)
                _lo_17449 = glam_release!(_lo_17449, glam_args)
                _remaining_17448 = glam_release!(_remaining_17448, glam_args)
            end
            _condition_17454 = glam_release!(_condition_17454, glam_args)
            __active_17482_alt_17509 = glam_release!(__active_17482_alt_17509, glam_args)
            _active_17482 = glam_release!(_active_17482, glam_args)
            _bucket_17447 = glam_release!(_bucket_17447, glam_args)
            _delta_17435 = glam_release!(_delta_17435, glam_args)
            _start_17436 = glam_release!(_start_17436, glam_args)
        else
            _condition_17466 = glam_release!(_condition_17466, glam_args)
            _G_L_17440 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_17443 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_17455 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_17456 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_17465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_17435_local_17717 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _condition_17465, _delta_17435, _start_17436, D, ) = kernel_e3264a69a73d456f892b57441fcb1e5f(_delta_17435, G, _D_bucket_17437, _start_17436, D, _G_L_17440, _G_H_17443, _bucket_17455, _remaining_17456, _condition_17465, __delta_17435_local_17717, finch_size(G, 0), finch_size(G, 1))
            __delta_17435_local_17717 = glam_release!(__delta_17435_local_17717, glam_args)
            _remaining_17456 = glam_release!(_remaining_17456, glam_args)
            while _condition_17465[]
                _condition_17465 = glam_release!(_condition_17465, glam_args)
                _lo_17457 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_17458 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_6568354ae369430ab200083cf86c14f0(_start_17436, _bucket_17455, _delta_17435, _D_bucket_17437, _G_H_17443, _G_L_17440, D, _lo_17457, _hi_17458, _changed_17473)
                while _changed_17473[]
                    _changed_17473 = glam_release!(_changed_17473, glam_args)
                    _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                    _D_prev_17474 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __lo_17457_local_18433 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_17458_local_18436 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_7ec8a3e653c04393a04a1f9a422231f3(D, _lo_17457, _hi_17458, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _start_17436, _D_prev_17474, _D_bucket_17437, __lo_17457_local_18433, __hi_17458_local_18436, finch_size(D, 0), finch_size(D, 1))
                    __hi_17458_local_18436 = glam_release!(__hi_17458_local_18436, glam_args)
                    __lo_17457_local_18433 = glam_release!(__lo_17457_local_18433, glam_args)
                    _init_arg_17497 = glam_size(_D_bucket_17437, 0)
                    _init_arg_17498 = glam_size(_D_bucket_17437, 1)
                    __D_bucket_17437_prev_17483 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1), ))
                    (__D_bucket_17437_prev_17483, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _hi_17458, _init_arg_17497, _init_arg_17498, _lo_17457, _start_17436, D, ) = kernel_1af87d0a76444bcfa0af3048058fc740(_D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _hi_17458, _init_arg_17497, _init_arg_17498, _lo_17457, _start_17436, D, __D_bucket_17437_prev_17483, finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1))
                    _active_17484 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17497[]) * Int(_init_arg_17498[]))), Int(_init_arg_17498[])), Int(_init_arg_17497[])))
                    _init_arg_17497 = glam_release!(_init_arg_17497, glam_args)
                    _init_arg_17498 = glam_release!(_init_arg_17498, glam_args)
                    __active_17484_nnz_count_17530 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_17484_nnz_count_17530 = glam_release!(__active_17484_nnz_count_17530, glam_args)
                    _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17437, 0), finch_size(_G_L_17440, 1), ))
                    _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __changed_17473_local_18530 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_17437_prev_17483, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_5b1beeb11ce847f8a6dc038b5203c98d(_D_bucket_17437, _G_L_17440, D, _D_prev_17474, __D_bucket_17437_prev_17483, _G_H_17443, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, _D_reached_17459, _changed_17473, __changed_17473_local_18530, finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1), finch_size(_G_L_17440, 1))
                    __changed_17473_local_18530 = glam_release!(__changed_17473_local_18530, glam_args)
                    _D_prev_17474 = glam_release!(_D_prev_17474, glam_args)
                    _D_reached_17459 = glam_release!(_D_reached_17459, glam_args)
                    _init_arg_17527 = glam_size(_active_17484, 0)
                    _init_arg_17528 = glam_size(_active_17484, 1)
                    __active_17484_alt_17526 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17527[]) * Int(_init_arg_17528[]))), Int(_init_arg_17528[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17527[]) + 1)), zeros(Bool, Int(_init_arg_17527[]) * Int(_init_arg_17528[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17527[])))
                    _init_arg_17527 = glam_release!(_init_arg_17527, glam_args)
                    _init_arg_17528 = glam_release!(_init_arg_17528, glam_args)
                    __active_17484_in_dense_17529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_df02e086bd5642d694b9b11f947ca4f7(__D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_in_dense_17529)
                    while _changed_17473[]
                        _changed_17473 = glam_release!(_changed_17473, glam_args)
                        _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                        _D_prev_17474 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_17457_local_18621 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17458_local_18624 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_a75ac451b1e5408e8535d7dcc69f9312(D, _lo_17457, _hi_17458, __D_bucket_17437_prev_17483, __active_17484_alt_17526, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _start_17436, _D_prev_17474, _D_bucket_17437, __lo_17457_local_18621, __hi_17458_local_18624, finch_size(D, 0), finch_size(D, 1))
                        __active_17484_in_dense_17529 = glam_release!(__active_17484_in_dense_17529, glam_args)
                        __hi_17458_local_18624 = glam_release!(__hi_17458_local_18624, glam_args)
                        __lo_17457_local_18621 = glam_release!(__lo_17457_local_18621, glam_args)
                        __active_17484_size_17532 = glam_size(_active_17484, 0)
                        __active_17484_size_17533 = glam_size(_active_17484, 1)
                        __D_bucket_17437_stored_17534 = glam_dimension_size(_D_bucket_17437, 0)
                        __D_bucket_17437_stored_17535 = glam_dimension_size(_D_bucket_17437, 1)
                        __active_17484_est_17536 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_17484_use_dense_17531 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_4ed53fd6bbc84ba2b6d1ed1c6a8ec792(__D_bucket_17437_stored_17534, __D_bucket_17437_stored_17535, __active_17484_size_17532, __active_17484_size_17533, __D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_est_17536, __active_17484_use_dense_17531)
                        __D_bucket_17437_stored_17534 = glam_release!(__D_bucket_17437_stored_17534, glam_args)
                        __D_bucket_17437_stored_17535 = glam_release!(__D_bucket_17437_stored_17535, glam_args)
                        __active_17484_est_17536 = glam_release!(__active_17484_est_17536, glam_args)
                        __active_17484_size_17532 = glam_release!(__active_17484_size_17532, glam_args)
                        __active_17484_size_17533 = glam_release!(__active_17484_size_17533, glam_args)
                        if __active_17484_use_dense_17531[]
                            _active_17484 = glam_release!(_active_17484, glam_args)
                            _active_17484 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1), ))
                            __active_17484_nnz_count_17530 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17484_nnz_count_17530_local_18753 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_nnz_count_17530, ) = kernel_09c96f0ad13e40ba9f8fb8b5d37a4848(__D_bucket_17437_prev_17483, _D_bucket_17437, __active_17484_alt_17526, _D_prev_17474, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _active_17484, __active_17484_nnz_count_17530, ___active_17484_nnz_count_17530_local_18753, finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1))
                            ___active_17484_nnz_count_17530_local_18753 = glam_release!(___active_17484_nnz_count_17530_local_18753, glam_args)
                            __active_17484_use_dense_17531 = glam_release!(__active_17484_use_dense_17531, glam_args)
                            __active_17484_stored_17537 = glam_nnz(_active_17484, __active_17484_nnz_count_17530, 0)
                            __active_17484_stored_17538 = glam_nnz(_active_17484, __active_17484_nnz_count_17530, 1)
                            __active_17484_nnz_count_17530 = glam_release!(__active_17484_nnz_count_17530, glam_args)
                            __active_17484_size_17539 = glam_size(_active_17484, 0)
                            __active_17484_size_17540 = glam_size(_active_17484, 1)
                            __active_17484_use_dense_17531 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_17484_to_sparse_17541 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_to_sparse_17541, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_e5ea1ee7f947400f88177112e9af9ca2(__active_17484_stored_17537, __active_17484_stored_17538, __active_17484_size_17539, __active_17484_size_17540, __D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_use_dense_17531, __active_17484_to_sparse_17541)
                            __active_17484_size_17539 = glam_release!(__active_17484_size_17539, glam_args)
                            __active_17484_size_17540 = glam_release!(__active_17484_size_17540, glam_args)
                            __active_17484_stored_17537 = glam_release!(__active_17484_stored_17537, glam_args)
                            __active_17484_stored_17538 = glam_release!(__active_17484_stored_17538, glam_args)
                            if __active_17484_to_sparse_17541[]
                                __active_17484_to_sparse_17541 = glam_release!(__active_17484_to_sparse_17541, glam_args)
                                __active_17484_alt_17526 = glam_release!(__active_17484_alt_17526, glam_args)
                                __active_17484_alt_17526 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17484, 0), finch_size(_active_17484, 1), ))
                                (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_8ac05537ca30405992c9360f7412056a(_active_17484, __D_bucket_17437_prev_17483, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_alt_17526, finch_size(_active_17484, 0), finch_size(_active_17484, 1))
                            else
                                __active_17484_to_sparse_17541 = glam_release!(__active_17484_to_sparse_17541, glam_args)
                            end
                        else
                            __active_17484_alt_17526 = glam_release!(__active_17484_alt_17526, glam_args)
                            __active_17484_alt_17526 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1), ))
                            (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_a7ce5dc97ad24bfcbb8cfc789e7783e2(__D_bucket_17437_prev_17483, _D_bucket_17437, __active_17484_use_dense_17531, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_alt_17526, finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1))
                        end
                        __active_17484_in_dense_17529 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, __active_17484_use_dense_17531, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_c92595f8fa9f458da38bf4ed692c02d1(__active_17484_use_dense_17531, __D_bucket_17437_prev_17483, __active_17484_alt_17526, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_in_dense_17529)
                        if __active_17484_use_dense_17531[]
                            __active_17484_use_dense_17531 = glam_release!(__active_17484_use_dense_17531, glam_args)
                            _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17484, 0), finch_size(_G_L_17440, 1), ))
                            (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_bucket_17437, _D_prev_17474, _D_reached_17459, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_7c33ff0462ce4c69a8cf6c4fb08ad1a0(_active_17484, _D_bucket_17437, __D_bucket_17437_prev_17483, _G_L_17440, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_prev_17474, _G_H_17443, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _D_reached_17459, finch_size(_active_17484, 0), finch_size(_active_17484, 1), finch_size(_G_L_17440, 1))
                        else
                            __active_17484_use_dense_17531 = glam_release!(__active_17484_use_dense_17531, glam_args)
                            _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17484_alt_17526, 0), finch_size(_G_L_17440, 1), ))
                            (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_bucket_17437, _D_prev_17474, _D_reached_17459, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_1e5b916b64c74cf283a435221ba6afa5(__active_17484_alt_17526, _D_bucket_17437, __D_bucket_17437_prev_17483, _G_L_17440, __active_17484_in_dense_17529, _D_prev_17474, _G_H_17443, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _D_reached_17459, finch_size(__active_17484_alt_17526, 0), finch_size(__active_17484_alt_17526, 1), finch_size(_G_L_17440, 1))
                        end
                        _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_17473_local_19108 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_a0de5ad69dc74fe69c08afeba8ed4dfa(D, _D_reached_17459, _D_prev_17474, __D_bucket_17437_prev_17483, __active_17484_alt_17526, __active_17484_in_dense_17529, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, _changed_17473, __changed_17473_local_19108, finch_size(D, 0), finch_size(D, 1))
                        __changed_17473_local_19108 = glam_release!(__changed_17473_local_19108, glam_args)
                        _D_prev_17474 = glam_release!(_D_prev_17474, glam_args)
                        _D_reached_17459 = glam_release!(_D_reached_17459, glam_args)
                    end
                    _changed_17473 = glam_release!(_changed_17473, glam_args)
                    __active_17484_in_alt_17542 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17484_in_alt_17542, _D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_7a665369d8734951aaaf23abffdab1db(__active_17484_in_dense_17529, _D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _start_17436, D, __active_17484_in_alt_17542)
                    __D_bucket_17437_prev_17483 = glam_release!(__D_bucket_17437_prev_17483, glam_args)
                    __active_17484_alt_17526 = glam_release!(__active_17484_alt_17526, glam_args)
                    __active_17484_in_dense_17529 = glam_release!(__active_17484_in_dense_17529, glam_args)
                    _active_17484 = glam_release!(_active_17484, glam_args)
                    _hi_17458 = glam_release!(_hi_17458, glam_args)
                    _lo_17457 = glam_release!(_lo_17457, glam_args)
                    if __active_17484_in_alt_17542[]
                        __active_17484_in_alt_17542 = glam_release!(__active_17484_in_alt_17542, glam_args)
                    else
                        __active_17484_in_alt_17542 = glam_release!(__active_17484_in_alt_17542, glam_args)
                    end
                    break
                end
                _changed_17473 = glam_release!(_changed_17473, glam_args)
                _init_arg_17501 = glam_size(_D_bucket_17437, 0)
                _hi_17458 = glam_release!(_hi_17458, glam_args)
                _lo_17457 = glam_release!(_lo_17457, glam_args)
                _init_arg_17502 = glam_size(_D_bucket_17437, 1)
                __D_bucket_17437_prev_17485 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1), ))
                (__D_bucket_17437_prev_17485, _D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _init_arg_17501, _init_arg_17502, _start_17436, D, ) = kernel_cfb0ef7d73ac4e20b0a40860b283fa91(_D_bucket_17437, _G_H_17443, _G_L_17440, _bucket_17455, _delta_17435, _init_arg_17501, _init_arg_17502, _start_17436, D, __D_bucket_17437_prev_17485, finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1))
                _active_17486 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17501[]) * Int(_init_arg_17502[]))), Int(_init_arg_17502[])), Int(_init_arg_17501[])))
                __active_17486_nnz_count_17563 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_17486_nnz_count_17563 = glam_release!(__active_17486_nnz_count_17563, glam_args)
                _D_reached_heavy_17462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_17437, 0), finch_size(_G_H_17443, 1), ))
                _remaining_17456 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_17465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_17455_local_19192 = Finch.Scalar{0, Int64}(0)
                __start_17436_local_19195 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_17435_local_19198 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_17456_local_19201 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_17437_prev_17485, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17486, _bucket_17455, _condition_17465, _delta_17435, _init_arg_17501, _init_arg_17502, _start_17436, D, ) = kernel_b6cff0f201da413ea0fbb1234a53b776(_D_bucket_17437, _G_H_17443, D, _bucket_17455, _start_17436, _delta_17435, __D_bucket_17437_prev_17485, _G_L_17440, _active_17486, _init_arg_17501, _init_arg_17502, _D_reached_heavy_17462, _remaining_17456, _condition_17465, __bucket_17455_local_19192, __start_17436_local_19195, __delta_17435_local_19198, __remaining_17456_local_19201, finch_size(_D_bucket_17437, 0), finch_size(_D_bucket_17437, 1), finch_size(_G_H_17443, 1))
                __bucket_17455_local_19192 = glam_release!(__bucket_17455_local_19192, glam_args)
                __delta_17435_local_19198 = glam_release!(__delta_17435_local_19198, glam_args)
                __remaining_17456_local_19201 = glam_release!(__remaining_17456_local_19201, glam_args)
                __start_17436_local_19195 = glam_release!(__start_17436_local_19195, glam_args)
                _D_reached_heavy_17462 = glam_release!(_D_reached_heavy_17462, glam_args)
                _remaining_17456 = glam_release!(_remaining_17456, glam_args)
                _active_17484 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17501[]) * Int(_init_arg_17502[]))), Int(_init_arg_17502[])), Int(_init_arg_17501[])))
                _init_arg_17501 = glam_release!(_init_arg_17501, glam_args)
                _init_arg_17502 = glam_release!(_init_arg_17502, glam_args)
                __active_17484_nnz_count_17530 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_17484_nnz_count_17530 = glam_release!(__active_17484_nnz_count_17530, glam_args)
                _init_arg_17560 = glam_size(_active_17486, 0)
                _init_arg_17561 = glam_size(_active_17486, 1)
                __active_17486_alt_17559 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17560[]) * Int(_init_arg_17561[]))), Int(_init_arg_17561[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17560[]) + 1)), zeros(Bool, Int(_init_arg_17560[]) * Int(_init_arg_17561[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17560[])))
                _init_arg_17560 = glam_release!(_init_arg_17560, glam_args)
                _init_arg_17561 = glam_release!(_init_arg_17561, glam_args)
                __active_17486_in_dense_17562 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_17437_prev_17485, __active_17486_alt_17559, __active_17486_in_dense_17562, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _condition_17465, _delta_17435, _start_17436, D, ) = kernel_a05306cf8f3c44c0a968e45fca158be6(__D_bucket_17437_prev_17485, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _condition_17465, _delta_17435, _start_17436, D, __active_17486_in_dense_17562)
                _init_arg_17544 = glam_size(_active_17484, 0)
                _init_arg_17545 = glam_size(_active_17484, 1)
                __active_17484_alt_17543 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17544[]) * Int(_init_arg_17545[]))), Int(_init_arg_17545[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17544[]) + 1)), zeros(Bool, Int(_init_arg_17544[]) * Int(_init_arg_17545[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17544[])))
                _init_arg_17544 = glam_release!(_init_arg_17544, glam_args)
                _init_arg_17545 = glam_release!(_init_arg_17545, glam_args)
                while _condition_17465[]
                    _condition_17465 = glam_release!(_condition_17465, glam_args)
                    _lo_17457 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_17458 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_b2f36a195d784353b1e24df8337e6d94(_start_17436, _bucket_17455, _delta_17435, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, D, _lo_17457, _hi_17458, _changed_17473)
                    __active_17486_in_dense_17562 = glam_release!(__active_17486_in_dense_17562, glam_args)
                    while _changed_17473[]
                        _changed_17473 = glam_release!(_changed_17473, glam_args)
                        _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                        _D_prev_17474 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_17437_prev_17483 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_17484_in_dense_17546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_17457_local_19377 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_17458_local_19380 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_17473_local_19383 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_783827bbb45c472983ca4d53ba809bd9(D, _lo_17457, _hi_17458, _G_L_17440, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _G_H_17443, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, _D_prev_17474, _D_bucket_17437, __D_bucket_17437_prev_17483, _D_reached_17459, _changed_17473, __active_17484_in_dense_17546, __lo_17457_local_19377, __hi_17458_local_19380, __changed_17473_local_19383, finch_size(D, 0), finch_size(D, 1))
                        __changed_17473_local_19383 = glam_release!(__changed_17473_local_19383, glam_args)
                        __hi_17458_local_19380 = glam_release!(__hi_17458_local_19380, glam_args)
                        __lo_17457_local_19377 = glam_release!(__lo_17457_local_19377, glam_args)
                        _D_prev_17474 = glam_release!(_D_prev_17474, glam_args)
                        _D_reached_17459 = glam_release!(_D_reached_17459, glam_args)
                        while _changed_17473[]
                            _changed_17473 = glam_release!(_changed_17473, glam_args)
                            _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                            _D_prev_17474 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_17437 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            __lo_17457_local_19444 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_17458_local_19447 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_7e1b1608cb8a4aeea44accd5d38e9185(D, _lo_17457, _hi_17458, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, _D_prev_17474, _D_bucket_17437, __lo_17457_local_19444, __hi_17458_local_19447, finch_size(D, 0), finch_size(D, 1))
                            __active_17484_in_dense_17546 = glam_release!(__active_17484_in_dense_17546, glam_args)
                            __hi_17458_local_19447 = glam_release!(__hi_17458_local_19447, glam_args)
                            __lo_17457_local_19444 = glam_release!(__lo_17457_local_19444, glam_args)
                            __active_17484_size_17548 = glam_size(_active_17484, 0)
                            __active_17484_size_17549 = glam_size(_active_17484, 1)
                            __D_bucket_17437_stored_17550 = glam_dimension_size(_D_bucket_17437, 0)
                            __D_bucket_17437_stored_17551 = glam_dimension_size(_D_bucket_17437, 1)
                            __active_17484_est_17552 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_17484_use_dense_17547 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_7896a69234b444d4902fe5e7cab9c93d(__D_bucket_17437_stored_17550, __D_bucket_17437_stored_17551, __active_17484_size_17548, __active_17484_size_17549, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_est_17552, __active_17484_use_dense_17547)
                            __D_bucket_17437_stored_17550 = glam_release!(__D_bucket_17437_stored_17550, glam_args)
                            __D_bucket_17437_stored_17551 = glam_release!(__D_bucket_17437_stored_17551, glam_args)
                            __active_17484_est_17552 = glam_release!(__active_17484_est_17552, glam_args)
                            __active_17484_size_17548 = glam_release!(__active_17484_size_17548, glam_args)
                            __active_17484_size_17549 = glam_release!(__active_17484_size_17549, glam_args)
                            if __active_17484_use_dense_17547[]
                                _active_17484 = glam_release!(_active_17484, glam_args)
                                _active_17484 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1), ))
                                __active_17484_nnz_count_17530 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___active_17484_nnz_count_17530_local_19620 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_nnz_count_17530, ) = kernel_86a67c5d079b44cd8a339cd81d717e11(__D_bucket_17437_prev_17483, _D_bucket_17437, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _active_17484, __active_17484_nnz_count_17530, ___active_17484_nnz_count_17530_local_19620, finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1))
                                ___active_17484_nnz_count_17530_local_19620 = glam_release!(___active_17484_nnz_count_17530_local_19620, glam_args)
                                __active_17484_use_dense_17547 = glam_release!(__active_17484_use_dense_17547, glam_args)
                                __active_17484_stored_17553 = glam_nnz(_active_17484, __active_17484_nnz_count_17530, 0)
                                __active_17484_stored_17554 = glam_nnz(_active_17484, __active_17484_nnz_count_17530, 1)
                                __active_17484_nnz_count_17530 = glam_release!(__active_17484_nnz_count_17530, glam_args)
                                __active_17484_size_17555 = glam_size(_active_17484, 0)
                                __active_17484_size_17556 = glam_size(_active_17484, 1)
                                __active_17484_use_dense_17547 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_17484_to_sparse_17557 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_to_sparse_17557, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_f8013350e09842eda6f771815ca7f204(__active_17484_stored_17553, __active_17484_stored_17554, __active_17484_size_17555, __active_17484_size_17556, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_use_dense_17547, __active_17484_to_sparse_17557)
                                __active_17484_size_17555 = glam_release!(__active_17484_size_17555, glam_args)
                                __active_17484_size_17556 = glam_release!(__active_17484_size_17556, glam_args)
                                __active_17484_stored_17553 = glam_release!(__active_17484_stored_17553, glam_args)
                                __active_17484_stored_17554 = glam_release!(__active_17484_stored_17554, glam_args)
                                if __active_17484_to_sparse_17557[]
                                    __active_17484_to_sparse_17557 = glam_release!(__active_17484_to_sparse_17557, glam_args)
                                    __active_17484_alt_17543 = glam_release!(__active_17484_alt_17543, glam_args)
                                    __active_17484_alt_17543 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17484, 0), finch_size(_active_17484, 1), ))
                                    (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_4bb8aa77fc3f47a38e838722bd16876d(_active_17484, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_alt_17543, finch_size(_active_17484, 0), finch_size(_active_17484, 1))
                                else
                                    __active_17484_to_sparse_17557 = glam_release!(__active_17484_to_sparse_17557, glam_args)
                                end
                            else
                                __active_17484_alt_17543 = glam_release!(__active_17484_alt_17543, glam_args)
                                __active_17484_alt_17543 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1), ))
                                (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_9c701166228e4a828573db053bef9d04(__D_bucket_17437_prev_17483, _D_bucket_17437, __D_bucket_17437_prev_17485, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_alt_17543, finch_size(__D_bucket_17437_prev_17483, 0), finch_size(__D_bucket_17437_prev_17483, 1))
                            end
                            __active_17484_in_dense_17546 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17484_use_dense_17547, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_a1bb0bea8b284a9a9386779d626a7526(__active_17484_use_dense_17547, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, __active_17484_in_dense_17546)
                            if __active_17484_use_dense_17547[]
                                __active_17484_use_dense_17547 = glam_release!(__active_17484_use_dense_17547, glam_args)
                                _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17484, 0), finch_size(_G_L_17440, 1), ))
                                (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _D_reached_17459, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_74fdec62a62b4607863bcf4adfcedbcf(_active_17484, _D_bucket_17437, __D_bucket_17437_prev_17483, _G_L_17440, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_prev_17474, _G_H_17443, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _D_reached_17459, finch_size(_active_17484, 0), finch_size(_active_17484, 1), finch_size(_G_L_17440, 1))
                            else
                                __active_17484_use_dense_17547 = glam_release!(__active_17484_use_dense_17547, glam_args)
                                _D_reached_17459 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17484_alt_17543, 0), finch_size(_G_L_17440, 1), ))
                                (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_bucket_17437, _D_prev_17474, _D_reached_17459, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_b4da985e02e0413f876a857061cd80d3(__active_17484_alt_17543, _D_bucket_17437, __D_bucket_17437_prev_17483, _G_L_17440, __D_bucket_17437_prev_17485, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_prev_17474, _G_H_17443, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, _D_reached_17459, finch_size(__active_17484_alt_17543, 0), finch_size(__active_17484_alt_17543, 1), finch_size(_G_L_17440, 1))
                            end
                            _changed_17473 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __changed_17473_local_20059 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _changed_17473, _delta_17435, _hi_17458, _lo_17457, _start_17436, D, ) = kernel_696c7ed119ec46fc922ec2fea500d56b(D, _D_reached_17459, _D_prev_17474, __D_bucket_17437_prev_17483, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_dense_17546, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _hi_17458, _lo_17457, _start_17436, _changed_17473, __changed_17473_local_20059, finch_size(D, 0), finch_size(D, 1))
                            __changed_17473_local_20059 = glam_release!(__changed_17473_local_20059, glam_args)
                            _D_prev_17474 = glam_release!(_D_prev_17474, glam_args)
                            _D_reached_17459 = glam_release!(_D_reached_17459, glam_args)
                        end
                        _changed_17473 = glam_release!(_changed_17473, glam_args)
                        __active_17484_in_alt_17558 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17484_in_alt_17558, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_58c4060f496343fcb78bee8241ebf143(__active_17484_in_dense_17546, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17484_in_alt_17558)
                        __D_bucket_17437_prev_17483 = glam_release!(__D_bucket_17437_prev_17483, glam_args)
                        __active_17484_in_dense_17546 = glam_release!(__active_17484_in_dense_17546, glam_args)
                        _hi_17458 = glam_release!(_hi_17458, glam_args)
                        _lo_17457 = glam_release!(_lo_17457, glam_args)
                        if __active_17484_in_alt_17558[]
                            __active_17484_in_alt_17558 = glam_release!(__active_17484_in_alt_17558, glam_args)
                            _active_17484 = glam_release!(_active_17484, glam_args)
                            _active_17484 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17484_alt_17543, 0), finch_size(__active_17484_alt_17543, 1), ))
                            __active_17484_nnz_count_17530 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_17484_nnz_count_17530_local_20108 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17484_nnz_count_17530, ) = kernel_dd2e8191a8d64b51ac8efac7290ae873(__active_17484_alt_17543, __D_bucket_17437_prev_17485, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, _active_17484, __active_17484_nnz_count_17530, ___active_17484_nnz_count_17530_local_20108, finch_size(__active_17484_alt_17543, 0), finch_size(__active_17484_alt_17543, 1))
                            ___active_17484_nnz_count_17530_local_20108 = glam_release!(___active_17484_nnz_count_17530_local_20108, glam_args)
                            __active_17484_nnz_count_17530 = glam_release!(__active_17484_nnz_count_17530, glam_args)
                        else
                            __active_17484_in_alt_17558 = glam_release!(__active_17484_in_alt_17558, glam_args)
                        end
                        break
                    end
                    _changed_17473 = glam_release!(_changed_17473, glam_args)
                    __active_17486_size_17565 = glam_size(_active_17486, 0)
                    _hi_17458 = glam_release!(_hi_17458, glam_args)
                    _lo_17457 = glam_release!(_lo_17457, glam_args)
                    __active_17486_size_17566 = glam_size(_active_17486, 1)
                    __D_bucket_17437_stored_17567 = glam_dimension_size(_D_bucket_17437, 0)
                    __D_bucket_17437_stored_17568 = glam_dimension_size(_D_bucket_17437, 1)
                    __active_17486_est_17569 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_17486_use_dense_17564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_5a556658dfe8477088537574ea323def(__D_bucket_17437_stored_17567, __D_bucket_17437_stored_17568, __active_17486_size_17565, __active_17486_size_17566, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_est_17569, __active_17486_use_dense_17564)
                    __D_bucket_17437_stored_17567 = glam_release!(__D_bucket_17437_stored_17567, glam_args)
                    __D_bucket_17437_stored_17568 = glam_release!(__D_bucket_17437_stored_17568, glam_args)
                    __active_17486_est_17569 = glam_release!(__active_17486_est_17569, glam_args)
                    __active_17486_size_17565 = glam_release!(__active_17486_size_17565, glam_args)
                    __active_17486_size_17566 = glam_release!(__active_17486_size_17566, glam_args)
                    if __active_17486_use_dense_17564[]
                        _active_17486 = glam_release!(_active_17486, glam_args)
                        _active_17486 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_17437_prev_17485, 0), finch_size(__D_bucket_17437_prev_17485, 1), ))
                        __active_17486_nnz_count_17563 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_17486_nnz_count_17563_local_20211 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_nnz_count_17563, ) = kernel_2b048302f00447be89caee89f609d33c(__D_bucket_17437_prev_17485, _D_bucket_17437, __active_17484_alt_17543, __active_17486_alt_17559, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _start_17436, D, _active_17486, __active_17486_nnz_count_17563, ___active_17486_nnz_count_17563_local_20211, finch_size(__D_bucket_17437_prev_17485, 0), finch_size(__D_bucket_17437_prev_17485, 1))
                        ___active_17486_nnz_count_17563_local_20211 = glam_release!(___active_17486_nnz_count_17563_local_20211, glam_args)
                        __active_17486_use_dense_17564 = glam_release!(__active_17486_use_dense_17564, glam_args)
                        __active_17486_stored_17570 = glam_nnz(_active_17486, __active_17486_nnz_count_17563, 0)
                        __active_17486_stored_17571 = glam_nnz(_active_17486, __active_17486_nnz_count_17563, 1)
                        __active_17486_nnz_count_17563 = glam_release!(__active_17486_nnz_count_17563, glam_args)
                        __active_17486_size_17572 = glam_size(_active_17486, 0)
                        __active_17486_size_17573 = glam_size(_active_17486, 1)
                        __active_17486_use_dense_17564 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_17486_to_sparse_17574 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_to_sparse_17574, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_94367022db1848dd9d6cfab865cf9a87(__active_17486_stored_17570, __active_17486_stored_17571, __active_17486_size_17572, __active_17486_size_17573, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_use_dense_17564, __active_17486_to_sparse_17574)
                        __active_17486_size_17572 = glam_release!(__active_17486_size_17572, glam_args)
                        __active_17486_size_17573 = glam_release!(__active_17486_size_17573, glam_args)
                        __active_17486_stored_17570 = glam_release!(__active_17486_stored_17570, glam_args)
                        __active_17486_stored_17571 = glam_release!(__active_17486_stored_17571, glam_args)
                        if __active_17486_to_sparse_17574[]
                            __active_17486_to_sparse_17574 = glam_release!(__active_17486_to_sparse_17574, glam_args)
                            __active_17486_alt_17559 = glam_release!(__active_17486_alt_17559, glam_args)
                            __active_17486_alt_17559 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17486, 0), finch_size(_active_17486, 1), ))
                            (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_a40407239ca245a483fae03c9675bdaf(_active_17486, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_alt_17559, finch_size(_active_17486, 0), finch_size(_active_17486, 1))
                        else
                            __active_17486_to_sparse_17574 = glam_release!(__active_17486_to_sparse_17574, glam_args)
                        end
                    else
                        __active_17486_alt_17559 = glam_release!(__active_17486_alt_17559, glam_args)
                        __active_17486_alt_17559 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_17437_prev_17485, 0), finch_size(__D_bucket_17437_prev_17485, 1), ))
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_49e6593ca6034bfaa92583ab6197aaa9(__D_bucket_17437_prev_17485, _D_bucket_17437, __active_17484_alt_17543, __active_17486_use_dense_17564, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_alt_17559, finch_size(__D_bucket_17437_prev_17485, 0), finch_size(__D_bucket_17437_prev_17485, 1))
                    end
                    __active_17486_in_dense_17562 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, __active_17486_use_dense_17564, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_e10a8615fe5d4d8792356ac01869bd82(__active_17486_use_dense_17564, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, __active_17486_in_dense_17562)
                    if __active_17486_use_dense_17564[]
                        __active_17486_use_dense_17564 = glam_release!(__active_17486_use_dense_17564, glam_args)
                        _D_reached_heavy_17462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17486, 0), finch_size(_G_H_17443, 1), ))
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, _D_bucket_17437, _D_reached_heavy_17462, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_56b3edcc984a483fb82acdb8385c427b(_active_17486, _D_bucket_17437, __D_bucket_17437_prev_17485, _G_H_17443, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, _G_L_17440, _active_17484, _bucket_17455, _delta_17435, _start_17436, D, _D_reached_heavy_17462, finch_size(_active_17486, 0), finch_size(_active_17486, 1), finch_size(_G_H_17443, 1))
                    else
                        __active_17486_use_dense_17564 = glam_release!(__active_17486_use_dense_17564, glam_args)
                        _D_reached_heavy_17462 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_17486_alt_17559, 0), finch_size(_G_H_17443, 1), ))
                        (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, _D_bucket_17437, _D_reached_heavy_17462, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, ) = kernel_7ab66096435b4c5bb0f8fc7638789d4c(__active_17486_alt_17559, _D_bucket_17437, __D_bucket_17437_prev_17485, _G_H_17443, __active_17484_alt_17543, __active_17486_in_dense_17562, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _delta_17435, _start_17436, D, _D_reached_heavy_17462, finch_size(__active_17486_alt_17559, 0), finch_size(__active_17486_alt_17559, 1), finch_size(_G_H_17443, 1))
                    end
                    _remaining_17456 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_17465 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_17455_local_20568 = Finch.Scalar{0, Int64}(0)
                    __start_17436_local_20571 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_17435_local_20574 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_17456_local_20577 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _bucket_17455, _condition_17465, _delta_17435, _start_17436, D, ) = kernel_ff1c53734fef427c9a226ce24953957b(D, _D_reached_heavy_17462, _bucket_17455, _start_17436, _delta_17435, __D_bucket_17437_prev_17485, __active_17484_alt_17543, __active_17486_alt_17559, __active_17486_in_dense_17562, _D_bucket_17437, _G_H_17443, _G_L_17440, _active_17484, _active_17486, _remaining_17456, _condition_17465, __bucket_17455_local_20568, __start_17436_local_20571, __delta_17435_local_20574, __remaining_17456_local_20577, finch_size(D, 0), finch_size(D, 1))
                    __bucket_17455_local_20568 = glam_release!(__bucket_17455_local_20568, glam_args)
                    __delta_17435_local_20574 = glam_release!(__delta_17435_local_20574, glam_args)
                    __remaining_17456_local_20577 = glam_release!(__remaining_17456_local_20577, glam_args)
                    __start_17436_local_20571 = glam_release!(__start_17436_local_20571, glam_args)
                    _D_reached_heavy_17462 = glam_release!(_D_reached_heavy_17462, glam_args)
                    _remaining_17456 = glam_release!(_remaining_17456, glam_args)
                end
                _condition_17465 = glam_release!(_condition_17465, glam_args)
                __active_17486_in_alt_17575 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17486_in_alt_17575, D, ) = kernel_5f06a93b99f54e2f8547d62d3e2fbb52(__active_17486_in_dense_17562, D, __active_17486_in_alt_17575)
                __D_bucket_17437_prev_17485 = glam_release!(__D_bucket_17437_prev_17485, glam_args)
                __active_17484_alt_17543 = glam_release!(__active_17484_alt_17543, glam_args)
                __active_17486_alt_17559 = glam_release!(__active_17486_alt_17559, glam_args)
                __active_17486_in_dense_17562 = glam_release!(__active_17486_in_dense_17562, glam_args)
                _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
                _G_H_17443 = glam_release!(_G_H_17443, glam_args)
                _G_L_17440 = glam_release!(_G_L_17440, glam_args)
                _active_17484 = glam_release!(_active_17484, glam_args)
                _active_17486 = glam_release!(_active_17486, glam_args)
                _bucket_17455 = glam_release!(_bucket_17455, glam_args)
                _delta_17435 = glam_release!(_delta_17435, glam_args)
                _start_17436 = glam_release!(_start_17436, glam_args)
                if __active_17486_in_alt_17575[]
                    __active_17486_in_alt_17575 = glam_release!(__active_17486_in_alt_17575, glam_args)
                else
                    __active_17486_in_alt_17575 = glam_release!(__active_17486_in_alt_17575, glam_args)
                end
                break
            end
            _condition_17465 = glam_release!(_condition_17465, glam_args)
            _D_bucket_17437 = glam_release!(_D_bucket_17437, glam_args)
            _G_H_17443 = glam_release!(_G_H_17443, glam_args)
            _G_L_17440 = glam_release!(_G_L_17440, glam_args)
            _bucket_17455 = glam_release!(_bucket_17455, glam_args)
            _delta_17435 = glam_release!(_delta_17435, glam_args)
            _start_17436 = glam_release!(_start_17436, glam_args)
        end
    else
        _condition_17468 = glam_release!(_condition_17468, glam_args)
        _init_arg_17479 = glam_size(D, 0)
        _init_arg_17480 = glam_size(D, 1)
        _changed_17477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_17477, _init_arg_17479, _init_arg_17480, D, G, ) = kernel_20288bd67a1140acbec8fae2e026e74d(_init_arg_17479, _init_arg_17480, D, G, _changed_17477)
        while _changed_17477[]
            _changed_17477 = glam_release!(_changed_17477, glam_args)
            _D_prev_17478 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _D_prev_17487 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_17478, _D_prev_17487, _init_arg_17479, _init_arg_17480, D, G, ) = kernel_bce32328d1e9429eb662daad150e4982(D, _init_arg_17479, _init_arg_17480, G, _D_prev_17478, _D_prev_17487, finch_size(D, 0), finch_size(D, 1))
            _active_17488 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17479[]) * Int(_init_arg_17480[]))), Int(_init_arg_17480[])), Int(_init_arg_17479[])))
            _init_arg_17479 = glam_release!(_init_arg_17479, glam_args)
            _init_arg_17480 = glam_release!(_init_arg_17480, glam_args)
            __active_17488_nnz_count_17580 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_17488_nnz_count_17580 = glam_release!(__active_17488_nnz_count_17580, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_17477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_17477_local_20651 = Finch.Scalar{false, Bool}(false)
            (_D_prev_17487, _active_17488, _changed_17477, D, G, ) = kernel_90382baef44e42c884e544f1aeeb7f3c(D, G, _D_prev_17478, _D_prev_17487, _active_17488, D_new, _changed_17477, __changed_17477_local_20651, finch_size(D, 0), finch_size(D, 1))
            __changed_17477_local_20651 = glam_release!(__changed_17477_local_20651, glam_args)
            _D_prev_17478 = glam_release!(_D_prev_17478, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_17577 = glam_size(_active_17488, 0)
            _init_arg_17578 = glam_size(_active_17488, 1)
            __active_17488_alt_17576 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_17577[]) * Int(_init_arg_17578[]))), Int(_init_arg_17578[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_17577[]) + 1)), zeros(Bool, Int(_init_arg_17577[]) * Int(_init_arg_17578[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_17577[])))
            _init_arg_17577 = glam_release!(_init_arg_17577, glam_args)
            _init_arg_17578 = glam_release!(_init_arg_17578, glam_args)
            __active_17488_in_dense_17579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17487, _active_17488, _changed_17477, D, G, ) = kernel_fd135c7b55d242ae8bf0e53aec863d78(__active_17488_alt_17576, _D_prev_17487, _active_17488, _changed_17477, D, G, __active_17488_in_dense_17579)
            while _changed_17477[]
                _changed_17477 = glam_release!(_changed_17477, glam_args)
                _D_prev_17478 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                (__active_17488_alt_17576, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_1e8412bb98b442e2b450261c67f8ab8f(D, __active_17488_alt_17576, _D_prev_17487, _active_17488, G, _D_prev_17478, finch_size(D, 0), finch_size(D, 1))
                __active_17488_in_dense_17579 = glam_release!(__active_17488_in_dense_17579, glam_args)
                __active_17488_size_17582 = glam_size(_active_17488, 0)
                __active_17488_size_17583 = glam_size(_active_17488, 1)
                _D_stored_17584 = glam_dimension_size(D, 0)
                _D_stored_17585 = glam_dimension_size(D, 1)
                __active_17488_est_17586 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_17488_use_dense_17581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17488_alt_17576, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_28ab2c7c242649d3b046cdb32737de21(_D_stored_17584, _D_stored_17585, __active_17488_size_17582, __active_17488_size_17583, __active_17488_alt_17576, _D_prev_17478, _D_prev_17487, _active_17488, D, G, __active_17488_est_17586, __active_17488_use_dense_17581)
                __active_17488_est_17586 = glam_release!(__active_17488_est_17586, glam_args)
                __active_17488_size_17582 = glam_release!(__active_17488_size_17582, glam_args)
                __active_17488_size_17583 = glam_release!(__active_17488_size_17583, glam_args)
                _D_stored_17584 = glam_release!(_D_stored_17584, glam_args)
                _D_stored_17585 = glam_release!(_D_stored_17585, glam_args)
                if __active_17488_use_dense_17581[]
                    _active_17488 = glam_release!(_active_17488, glam_args)
                    _active_17488 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_17487, 0), finch_size(_D_prev_17487, 1), ))
                    __active_17488_nnz_count_17580 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_17488_nnz_count_17580_local_20776 = Finch.Scalar{0, Int64}(0)
                    (__active_17488_alt_17576, _D_prev_17478, _D_prev_17487, _active_17488, D, G, __active_17488_nnz_count_17580, ) = kernel_56516c3beba14a51a691f366e8df07af(_D_prev_17487, D, __active_17488_alt_17576, _D_prev_17478, G, _active_17488, __active_17488_nnz_count_17580, ___active_17488_nnz_count_17580_local_20776, finch_size(_D_prev_17487, 0), finch_size(_D_prev_17487, 1))
                    ___active_17488_nnz_count_17580_local_20776 = glam_release!(___active_17488_nnz_count_17580_local_20776, glam_args)
                    __active_17488_use_dense_17581 = glam_release!(__active_17488_use_dense_17581, glam_args)
                    __active_17488_stored_17587 = glam_nnz(_active_17488, __active_17488_nnz_count_17580, 0)
                    __active_17488_stored_17588 = glam_nnz(_active_17488, __active_17488_nnz_count_17580, 1)
                    __active_17488_nnz_count_17580 = glam_release!(__active_17488_nnz_count_17580, glam_args)
                    __active_17488_size_17589 = glam_size(_active_17488, 0)
                    __active_17488_size_17590 = glam_size(_active_17488, 1)
                    __active_17488_use_dense_17581 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_17488_to_sparse_17591 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_17488_alt_17576, __active_17488_to_sparse_17591, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_cffb7ac638e84f2e9370343b797f6887(__active_17488_stored_17587, __active_17488_stored_17588, __active_17488_size_17589, __active_17488_size_17590, __active_17488_alt_17576, _D_prev_17478, _D_prev_17487, _active_17488, D, G, __active_17488_use_dense_17581, __active_17488_to_sparse_17591)
                    __active_17488_size_17589 = glam_release!(__active_17488_size_17589, glam_args)
                    __active_17488_size_17590 = glam_release!(__active_17488_size_17590, glam_args)
                    __active_17488_stored_17587 = glam_release!(__active_17488_stored_17587, glam_args)
                    __active_17488_stored_17588 = glam_release!(__active_17488_stored_17588, glam_args)
                    if __active_17488_to_sparse_17591[]
                        __active_17488_to_sparse_17591 = glam_release!(__active_17488_to_sparse_17591, glam_args)
                        __active_17488_alt_17576 = glam_release!(__active_17488_alt_17576, glam_args)
                        __active_17488_alt_17576 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_17488, 0), finch_size(_active_17488, 1), ))
                        (__active_17488_alt_17576, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_b695b37601494e6b8eda88070fcd75a7(_active_17488, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, D, G, __active_17488_alt_17576, finch_size(_active_17488, 0), finch_size(_active_17488, 1))
                    else
                        __active_17488_to_sparse_17591 = glam_release!(__active_17488_to_sparse_17591, glam_args)
                    end
                else
                    __active_17488_alt_17576 = glam_release!(__active_17488_alt_17576, glam_args)
                    __active_17488_alt_17576 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_17487, 0), finch_size(_D_prev_17487, 1), ))
                    (__active_17488_alt_17576, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_806102cc30e841c48c9696d53213c419(_D_prev_17487, D, __active_17488_use_dense_17581, _D_prev_17478, _active_17488, G, __active_17488_alt_17576, finch_size(_D_prev_17487, 0), finch_size(_D_prev_17487, 1))
                end
                __active_17488_in_dense_17579 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_17488_alt_17576, __active_17488_in_dense_17579, __active_17488_use_dense_17581, _D_prev_17478, _D_prev_17487, _active_17488, D, G, ) = kernel_973cfd97a0b54ae48ed25a0b86a9c29d(__active_17488_use_dense_17581, __active_17488_alt_17576, _D_prev_17478, _D_prev_17487, _active_17488, D, G, __active_17488_in_dense_17579)
                if __active_17488_use_dense_17581[]
                    __active_17488_use_dense_17581 = glam_release!(__active_17488_use_dense_17581, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_17488, 0), finch_size(G, 1), ))
                    (__active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17478, _D_prev_17487, _active_17488, D, D_new, G, ) = kernel_5232834805fb49468310bc4cbe7f1f11(_active_17488, D, _D_prev_17487, G, __active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17478, D_new, finch_size(_active_17488, 0), finch_size(_active_17488, 1), finch_size(G, 1))
                else
                    __active_17488_use_dense_17581 = glam_release!(__active_17488_use_dense_17581, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_17488_alt_17576, 0), finch_size(G, 1), ))
                    (__active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17478, _D_prev_17487, _active_17488, D, D_new, G, ) = kernel_d1061203976f486a99830f97e79be6a2(__active_17488_alt_17576, D, _D_prev_17487, G, __active_17488_in_dense_17579, _D_prev_17478, _active_17488, D_new, finch_size(__active_17488_alt_17576, 0), finch_size(__active_17488_alt_17576, 1), finch_size(G, 1))
                end
                _changed_17477 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_17477_local_21005 = Finch.Scalar{false, Bool}(false)
                (__active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17487, _active_17488, _changed_17477, D, G, ) = kernel_74e1b19f51844319a327cd171cf5b27e(D, D_new, _D_prev_17478, __active_17488_alt_17576, __active_17488_in_dense_17579, _D_prev_17487, _active_17488, G, _changed_17477, __changed_17477_local_21005, finch_size(D, 0), finch_size(D, 1))
                __changed_17477_local_21005 = glam_release!(__changed_17477_local_21005, glam_args)
                _D_prev_17478 = glam_release!(_D_prev_17478, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_17477 = glam_release!(_changed_17477, glam_args)
            __active_17488_in_alt_17592 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_17488_in_alt_17592, D, ) = kernel_5f06a93b99f54e2f8547d62d3e2fbb52(__active_17488_in_dense_17579, D, __active_17488_in_alt_17592)
            __active_17488_alt_17576 = glam_release!(__active_17488_alt_17576, glam_args)
            __active_17488_in_dense_17579 = glam_release!(__active_17488_in_dense_17579, glam_args)
            _D_prev_17487 = glam_release!(_D_prev_17487, glam_args)
            _active_17488 = glam_release!(_active_17488, glam_args)
            if __active_17488_in_alt_17592[]
                __active_17488_in_alt_17592 = glam_release!(__active_17488_in_alt_17592, glam_args)
            else
                __active_17488_in_alt_17592 = glam_release!(__active_17488_in_alt_17592, glam_args)
            end
            break
        end
        _changed_17477 = glam_release!(_changed_17477, glam_args)
        _init_arg_17479 = glam_release!(_init_arg_17479, glam_args)
        _init_arg_17480 = glam_release!(_init_arg_17480, glam_args)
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
