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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13899 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13900 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#13899_local#14061 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#13900, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_f9830f2bcd8b4596aa3444097f355da1(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v5 .= true
        for v9 = 1:v7
            for v10 = 1:v8
                v5[] &= (0 <= v2[v10,v9])
            end
        end
        v4 .= false
        v4[] <<Finch.initwrite(false)>>= v5[]
        return v4,v0,v2
    end
end)

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#13872_local#14076 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#13871, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_6abae8eb1e6a40698f3eea5f29e617b6(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13874 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13881 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13898 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13871_local#14101 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#13881_local#14104 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#13873, #condition#13898, #delta#13871, #init_arg#13874, #start#13872, D, G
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
    Finch.@finch_kernel function kernel_b932eb841cef470583fab617eafbcb66(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13883 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13888 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13873, #D_reached#13886, #bucket#13882, #condition#13888, #delta#13871, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f654049bc5b341f7ac38b4bb78c0c314(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

# block kernel 4
# arguments: #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13901 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#13886_alt#13928, ##active#13911_alt#13940, #active#13911, #bucket#13882, #changed#13901, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dce31b4688ff4b80879d9f7c7515938e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v1,v10,v2,v9,v8,v0,v6,v7
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_nnz_count#13931 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#13884_local#14239 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13885_local#14242 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13901_local#14245 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#13886_nnz_count#13931_local#14248 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_in_dense#13930, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_reached#13886, #active#13911, #bucket#13882, #changed#13901, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G, ##D_reached#13886_nnz_count#13931
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = Finch.Scalar{0, Int64}(0)
        v21 = 1
    Finch.@finch_kernel function kernel_5b1c874bf508472cb80a249c65708e31(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v17 .= 0.0
        v17[] := v1[]
        v18 .= 0.0
        v18[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v30 = 1:v21
            let v31 = v0[v30]
                v10[v30] <<Finch.initwrite(Inf)>>= v31
                v11[v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v31 >= v17[]),(v31 < v18[])),v31,Inf)
            end
        end
        v12 .= Inf
        for v32 = 1:v21
            let v33 = v11[v32]
                if !isequal(v33,Inf)
                    for v34 = 1:v21
                        v12[v34] <<min>>= (v33 + v3[v34,v32])
                    end
                end
            end
        end
        v20 .= 0
        for v35 = 1:v21
            let v36 = v12[v35]
                v20[] += !isequal(v36,Inf)
                v0[v35] <<min>>= v36
            end
        end
        v19 .= false
        for v37 = 1:v21
            v19[] |= !isequal(v0[v37],v10[v37])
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13884_local#14330 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13885_local#14333 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = 1
    Finch.@finch_kernel function kernel_e3a35058f36a4c6e988c94256ed054bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v12 .= Inf
        v13 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                v12[v26] <<Finch.initwrite(Inf)>>= v27
                v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v27 >= v14[]),(v27 < v15[])),v27,Inf)
            end
        end
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v1,v10,v0,v11
    end
end)

# block kernel 7
# arguments: ###active#13911_alt#13940_size#13946 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13911_size#13945 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_est#13947 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13911_use_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_use_dense#13944, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c707f369e5f0475d8a947f1598d23fcf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(v0[],v1[])
        v17[] := (v16[] > (0.04 * v1[]))
        return v2,v3,v4,v17,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13911_nnz_count#13943 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13911_nnz_count#13943_local#14451 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G, ##active#13911_nnz_count#13943
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_568ed07c544146d7be6fb59a08927880(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= 0
        for v26 = 1:v16
            let v27 = v1[v26]
                let v28 = v0[v26]
                    v13[v26] := !isequal(v28,v27)
                    v15[] += !isequal(!isequal(v28,v27),false)
                end
            end
        end
        v14 .= 0
        v14[] := v15[]
        return v0,v2,v3,v1,v4,v5,v13,v6,v7,v8,v9,v10,v11,v12,v14
    end
end)

# block kernel 9
# arguments: ##active#13911_stored#13948 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13911_size#13949 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_use_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_to_sparse#13950 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_to_sparse#13950, ##active#13911_use_dense#13944, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8c3068e79ee544bf8a1ed4c1a9db439c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v4,v17,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 10
# arguments: #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_use_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_use_dense#13944, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_c20974c68dfe4cb7889c9f84c8a1ae74(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v25 = 1:v15
            let v26 = v0[v25]
                if !isequal(v26,false)
                    v14[v25] <<Finch.initwrite(false)>>= v26
                end
            end
        end
        return v1,v2,v14,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 11
# arguments: ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_use_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_use_dense#13944, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_c1e3d58ec9984ca1b323631abd9560ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= false
        for v25 = 1:v15
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(!isequal(v27,v26),false)
                        v14[v25] <<Finch.initwrite(false)>>= !isequal(v27,v26)
                    end
                end
            end
        end
        return v0,v2,v14,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 12
# arguments: ##active#13911_use_dense#13944 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_dense#13942, ##active#13911_use_dense#13944, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1d0ca20499884ab28eb4ec5a0b2b711f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v15,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 13
# arguments: #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_21d21c0747d5414a9515ebb44aa89d07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v25 = 1:v15
            if v0[v25]
                v2[v25] := v1[v25]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 14
# arguments: ###D_reached#13886_alt#13928_size#13934 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13886_size#13933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_est#13935 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_db3933a9126a482c939c16fb34fcb5de(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v18,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 15
# arguments: #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_nnz_count#13931 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13886_nnz_count#13931_local#14840 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G, ##D_reached#13886_nnz_count#13931
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_38550796fa5542f5886d2cb311dbe7f2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v14 .= Inf
        for v27 = 1:v17
            let v28 = v1[v27]
                let v29 = v0[v27]
                    if !isequal(v29,false)
                        if !isequal(v28,Inf)
                            for v30 = 1:v20
                                v14[v30] <<min>>= (ifelse(v29,0,Inf) + v28 + v2[v30,v27])
                            end
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v31 = 1:v20
            v16[] += !isequal(v14[v31],Inf)
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v5,v6,v7,v14,v0,v8,v9,v10,v11,v12,v13,v2,v15
    end
end)

# block kernel 16
# arguments: ##D_reached#13886_stored#13936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13886_size#13937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_to_sparse#13938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_to_sparse#13938, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ddc40b2c781749d9b00da82423e59202(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v3,v17,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 17
# arguments: #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_2395c4e589bf49598487165d7586a128(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= Inf
        for v24 = 1:v15
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v14[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v14,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 18
# arguments: #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_fec27f692f1245fd9780ef9853709ea1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v19
                                let v30 = v2[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v15[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_5bb1fbe663af44779d152a21cf430197(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v25 = 1:v15
            if v0[v25]
                v2[v25] := v1[v25]
            end
        end
        return v2,v3,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 20
# arguments: ###D_reached#13886_alt#13928_size#13934 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13886_size#13933 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_est#13935 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_bucket#13873, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
# reuses kernel_db3933a9126a482c939c16fb34fcb5de

# block kernel 21
# arguments: ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_nnz_count#13931 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13886_nnz_count#13931_local#15065 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G, ##D_reached#13886_nnz_count#13931
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_69d3fe4ab5604256b920c75d6418fce3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v14 .= Inf
        for v27 = 1:v17
            let v28 = v1[v27]
                let v29 = v0[v27]
                    if !isequal(v29,false)
                        if !isequal(v28,Inf)
                            for v30 = 1:v20
                                v14[v30] <<min>>= (ifelse(v29,0,Inf) + v28 + v2[v30,v27])
                            end
                        end
                    end
                end
            end
        end
        v16 .= 0
        for v31 = 1:v20
            v16[] += !isequal(v14[v31],Inf)
        end
        v15 .= 0
        v15[] := v16[]
        return v3,v4,v0,v5,v6,v14,v7,v8,v9,v10,v11,v12,v13,v2,v15
    end
end)

# block kernel 22
# arguments: ##D_reached#13886_stored#13936 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13886_size#13937 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_to_sparse#13938 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_to_sparse#13938, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
# reuses kernel_ddc40b2c781749d9b00da82423e59202

# block kernel 23
# arguments: #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
# reuses kernel_2395c4e589bf49598487165d7586a128

# block kernel 24
# arguments: ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_99ad3f8eafcd430693725901595ee3a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v19)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v19
                                let v30 = v2[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v15[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: ##D_reached#13886_use_dense#13932 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_in_dense#13930, ##D_reached#13886_use_dense#13932, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_869cfb4ca49246ce9823ae029f743606(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v15,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 26
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_in_dense#13930, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_83872acd30e140459531300e0610a82f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v24 = 1:v15
            v0[v24] <<min>>= v1[v24]
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 27
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_in_dense#13930, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_prev#13902, #D_reached#13886, #active#13911, #bucket#13882, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_abbaa0e3ba354073aac0a3303f51fa8e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v24 = 1:v15
            v0[v24] <<min>>= v1[v24]
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13902 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13910 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached#13886 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13885 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13901 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13901_local#15319 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13873_prev#13910, ##D_reached#13886_alt#13928, ##D_reached#13886_in_dense#13930, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #D_reached#13886, #active#13911, #bucket#13882, #changed#13901, #delta#13871, #hi#13885, #lo#13884, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_a9c860da1f52491cbca141c51f456687(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v26 = 1:v17
            v16[] |= !isequal(v0[v26],v1[v26])
        end
        v15 .= false
        v15[] := v16[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v15,v10,v11,v12,v13,v0,v14
    end
end)

# block kernel 29
# arguments: ##D_reached#13886_in_dense#13930 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13886_in_alt#13939 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#13886_alt#13928, ##D_reached#13886_in_alt#13939, ##active#13911_alt#13940, ##active#13911_in_dense#13942, #active#13911, #bucket#13882, #delta#13871, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_399f065b9c624587af7f8a53c287fdec(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

# block kernel 30
# arguments: ##active#13911_in_dense#13942 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13911_in_alt#13951 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#13886_alt#13928, ##active#13911_alt#13940, ##active#13911_in_alt#13951, #active#13911, #bucket#13882, #delta#13871, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9385222197b84940a26b47b7d5297a92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 31
# arguments: ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13911_nnz_count#13943 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13911_nnz_count#13943_local#15373 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_reached#13886_alt#13928, ##active#13911_alt#13940, #active#13911, #bucket#13882, #delta#13871, #start#13872, D, G, ##active#13911_nnz_count#13943
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
    Finch.@finch_kernel function kernel_aa4f2a28f7e7454a8604f78d7b8f562c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= false
        v9 .= 0
        for v16 = 1:v10
            let v17 = v0[v16]
                v7[v16] <<Finch.initwrite(false)>>= v17
                v9[] += !isequal(v17,false)
            end
        end
        v8 .= 0
        v8[] := v9[]
        return v1,v0,v7,v2,v3,v4,v5,v6,v8
    end
end)

# block kernel 32
# arguments: #bucket#13882 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13886_alt#13928 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13911_alt#13940 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13911 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13883 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13888 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13882_local#14278 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13872_local#14281 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13871_local#14284 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13883_local#14287 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_reached#13886_alt#13928, ##active#13911_alt#13940, #active#13911, #bucket#13882, #condition#13888, #delta#13871, #start#13872, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_ac8a9367e66f4df9a07a20fb40ae459a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v10 .= 0
        v10[] := v0[]
        v11 .= Inf
        v11[] := v2[]
        v12 .= 0.0
        v12[] := v3[]
        v10[] += 1
        v13 .= 0
        for v20 = 1:v14
            let v21 = v1[v20]
                v13[] += Finch.and((v21 >= (v11[] + (v10[] * v12[]))),!isequal(v21,Inf))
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
# arguments: #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13874 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##delta#13871_local#14135 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13873, #G_H#13878, #G_L#13875, #delta#13871, #init_arg#13874, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_70190b7dc47c4cadb91b2b147a7257fd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8 .= 0.0
        v8[] := v0[]
        v6 .= Inf
        v7 .= Inf
        for v17 = 1:v9
            for v18 = 1:v10
                let v19 = v1[v18,v17]
                    if !isequal(ifelse(!((v8[] <= v19)),v19,Inf),Inf)
                        v6[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!((v8[] <= v19)),v19,Inf)
                    end
                    if !isequal(ifelse((v8[] <= v19),v19,Inf),Inf)
                        v7[v18,v17] <<Finch.initwrite(Inf)>>= ifelse((v8[] <= v19),v19,Inf)
                    end
                end
            end
        end
        return v2,v7,v6,v0,v3,v4,v5
    end
end)

# block kernel 34
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13890 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13897 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #condition#13897, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_71b32af4de5d45f882e2d7f2fb395e37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

# block kernel 35
# arguments: #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e826d3b0a43645749469df2ee92a0a53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v8[] := (v0[] + (v1[] * v2[]))
        v9[] := (v0[] + ((v1[] + 1) * v2[]))
        v10[] := true
        return v3,v4,v5,v6,v1,v10,v2,v9,v8,v0,v7
    end
end)

# block kernel 36
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13891_local#15461 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13892_local#15464 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13873, #D_prev#13905, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = 1
    Finch.@finch_kernel function kernel_9d73b6f4d6044039a042d07baa4e79f4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v1[]
        v11 .= 0.0
        v11[] := v2[]
        v8 .= Inf
        v9 .= Inf
        for v19 = 1:v12
            let v20 = v0[v19]
                v8[v19] <<Finch.initwrite(Inf)>>= v20
                v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v20 >= v10[]),(v20 < v11[])),v20,Inf)
            end
        end
        return v9,v8,v3,v4,v5,v6,v2,v1,v7,v0
    end
end)

# block kernel 37
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13922 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, #D_bucket#13873, #D_prev#13905, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #hi#13892, #init_arg#13922, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = 1
    Finch.@finch_kernel function kernel_c1b5e24cd3564dc9b4adf1be3b9540d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v20 = 1:v12
            v11[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v11,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 38
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#13904_local#15545 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#13893_nnz_count#13955_local#15548 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e6983bc8c2ec4d30aaeda54d826a25fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v12 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    for v29 = 1:v19
                        v12[v29] <<min>>= (v28 + v1[v29,v27])
                    end
                end
            end
        end
        v16 .= 0
        for v30 = 1:v19
            let v31 = v12[v30]
                v16[] += !isequal(v31,Inf)
                v2[v30] <<min>>= v31
            end
        end
        v15 .= false
        for v32 = 1:v19
            v15[] |= !isequal(v2[v32],v3[v32])
        end
        v13 .= false
        v13[] := v15[]
        v14 .= 0
        v14[] := v16[]
        return v4,v0,v12,v5,v1,v6,v7,v13,v8,v9,v10,v11,v2,v14
    end
end)

# block kernel 39
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8617a1d9cca5405baa3f10c513f59d9e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 40
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_835800f1d3cf4d14b9acec8cbdc48ee3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13891_local#15680 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13892_local#15683 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = 1
    Finch.@finch_kernel function kernel_7e3725f2c1fc4a96b1055fc8f12dd13d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= 0.0
        v15[] := v1[]
        v16 .= 0.0
        v16[] := v2[]
        v13 .= Inf
        v14 .= Inf
        for v29 = 1:v17
            let v30 = v0[v29]
                v13[v29] <<Finch.initwrite(Inf)>>= v30
                v14[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v15[]),(v30 < v16[])),v30,Inf)
            end
        end
        return v3,v4,v5,v14,v13,v6,v7,v8,v9,v10,v11,v2,v1,v12,v0
    end
end)

# block kernel 42
# arguments: ###active#13913_alt#13964_size#13970 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13913_size#13969 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_est#13971 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13913_use_dense#13968 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_use_dense#13968, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_59956c80c85f42e2b4bcb2cbac96d850(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 43
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13913_nnz_count#13967 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13913_nnz_count#13967_local#15813 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##active#13913_nnz_count#13967
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_de77ef66eb0a4ba8829a9753d3318930(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= 0
        for v29 = 1:v17
            let v30 = v1[v29]
                let v31 = v0[v29]
                    v14[v29] := !isequal(v31,v30)
                    v16[] += !isequal(!isequal(v31,v30),false)
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v0,v2,v3,v1,v4,v5,v6,v7,v14,v8,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 44
# arguments: ##active#13913_stored#13972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13913_size#13973 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_to_sparse#13974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_to_sparse#13974, ##active#13913_use_dense#13968, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_79cf5930bc2c42bdb0dea6efbffac47a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v18,v17,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 45
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13968 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_use_dense#13968, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_7f6d9c199c014bfca2a69844000c4b47(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v28 = 1:v16
            let v29 = v0[v28]
                if !isequal(v29,false)
                    v15[v28] <<Finch.initwrite(false)>>= v29
                end
            end
        end
        return v1,v2,v15,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13968 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_use_dense#13968, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_c229fad2322d4c6490d279b7dd5ceb16(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v28 = 1:v16
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(!isequal(v30,v29),false)
                        v15[v28] <<Finch.initwrite(false)>>= !isequal(v30,v29)
                    end
                end
            end
        end
        return v0,v2,v15,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 47
# arguments: ##active#13913_use_dense#13968 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_in_dense#13966, ##active#13913_use_dense#13968, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f25e7733133946968ab4870be05ec223(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v16,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_e2972e30eccf4617ad274d728e389692(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v28 = 1:v16
            if v0[v28]
                v2[v28] := v1[v28]
            end
        end
        return v2,v3,v4,v5,v1,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 49
# arguments: ###D_reached#13893_alt#13952_size#13958 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_size#13957 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_est#13959 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8f4b25e68bee42588a60b813357466fc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v19,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 50
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13893_nnz_count#13955_local#16241 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v21 = 1
    Finch.@finch_kernel function kernel_95b9a00f4a03426ab8708ab13c4cb71d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21)
        v15 .= Inf
        for v30 = 1:v18
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(v32,false)
                        if !isequal(v31,Inf)
                            for v33 = 1:v21
                                v15[v33] <<min>>= (ifelse(v32,0,Inf) + v31 + v2[v33,v30])
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v34 = 1:v21
            v17[] += !isequal(v15[v34],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v1,v7,v15,v8,v2,v0,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 51
# arguments: ##D_reached#13893_stored#13960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13893_size#13961 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_to_sparse#13962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_to_sparse#13962, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fd033f53ddca422b90a76c4d22a73a03(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v19,v18,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 52
# arguments: #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_76540fbaee89402d846d57f5df78a5a6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v29 = 1:v17
            let v30 = v0[v29]
                if !isequal(v30,Inf)
                    v16[v29] <<Finch.initwrite(Inf)>>= v30
                end
            end
        end
        return v1,v16,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 53
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_2f68270cf4f4438589dc1fe341e5c36e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v16 .= Inf
        for v29 = 1:v17
            let v30 = v1[v29]
                let v31 = v0[v29]
                    if !isequal(v31,false)
                        if !isequal(v30,Inf)
                            for v32 = 1:v20
                                let v33 = v2[v32,v29]
                                    if !isequal((ifelse(v31,0,Inf) + v30 + v33),Inf)
                                        v16[v32] <<min>>= (ifelse(v31,0,Inf) + v30 + v33)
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
# arguments: ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_7b1463195d4e404fb723a875da3cc561(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v28 = 1:v16
            if v0[v28]
                v2[v28] := v1[v28]
            end
        end
        return v2,v3,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 55
# arguments: ###D_reached#13893_alt#13952_size#13958 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_size#13957 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_est#13959 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_8f4b25e68bee42588a60b813357466fc

# block kernel 56
# arguments: ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13893_nnz_count#13955_local#16492 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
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
        v21 = 1
    Finch.@finch_kernel function kernel_c974aced01484c068db6cfcaceb9e83e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21)
        v15 .= Inf
        for v30 = 1:v18
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(v32,false)
                        if !isequal(v31,Inf)
                            for v33 = 1:v21
                                v15[v33] <<min>>= (ifelse(v32,0,Inf) + v31 + v2[v33,v30])
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v34 = 1:v21
            v17[] += !isequal(v15[v34],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v0,v5,v1,v6,v15,v7,v2,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 57
# arguments: ##D_reached#13893_stored#13960 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13893_size#13961 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_to_sparse#13962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_to_sparse#13962, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_fd033f53ddca422b90a76c4d22a73a03

# block kernel 58
# arguments: #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_76540fbaee89402d846d57f5df78a5a6

# block kernel 59
# arguments: ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_0e997cbb6c5e4a52aaede2e379a4d1be(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v16 .= Inf
        for v29 = 1:v17
            let v30 = v1[v29]
                let v31 = v0[v29]
                    if !isequal(v31,false)
                        if !isequal(v30,Inf)
                            for v32 = 1:v20
                                let v33 = v2[v32,v29]
                                    if !isequal((ifelse(v31,0,Inf) + v30 + v33),Inf)
                                        v16[v32] <<min>>= (ifelse(v31,0,Inf) + v30 + v33)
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
# arguments: ##D_reached#13893_use_dense#13956 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, ##D_reached#13893_use_dense#13956, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3fb23394097a4d638ea2b77d85ce0d3b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v17,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_7636d3ea36a74aeeae20de495472a494(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v0[v29] <<min>>= v1[v29]
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 62
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_1016bfb67a0341bc8f471cb39ceff6e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v29 = 1:v17
            v0[v29] <<min>>= v1[v29]
        end
        return v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 63
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13964 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13904_local#16785 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13873_prev#13912, ##D_reached#13893_alt#13952, ##D_reached#13893_in_dense#13954, ##active#13913_alt#13964, ##active#13913_in_dense#13966, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #active#13913, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = 1
    Finch.@finch_kernel function kernel_89ff8a41513d4cccbc26b20130e0c6a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18 .= false
        for v31 = 1:v19
            v18[] |= !isequal(v0[v31],v1[v31])
        end
        v17 .= false
        v17[] := v18[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v17,v13,v14,v15,v16,v0
    end
end)

# block kernel 64
# arguments: ##D_reached#13893_in_dense#13954 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_alt#13963 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached#13893_alt#13952, ##D_reached#13893_in_alt#13963, ##active#13913_in_dense#13966, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ca896e3639a148bdae6fd3e1965e6a92(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 65
# arguments: ##D_reached#13893_alt#13952 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13893_nnz_count#13955_local#16819 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13913_in_dense#13966, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = 1
    Finch.@finch_kernel function kernel_43b9aba51c2049638d7ebcb57e156886(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v11 .= 0
        for v20 = 1:v12
            let v21 = v0[v20]
                v9[v20] <<Finch.initwrite(Inf)>>= v21
                v11[] += !isequal(v21,Inf)
            end
        end
        v10 .= 0
        v10[] := v11[]
        return v1,v2,v9,v3,v4,v5,v6,v7,v8,v10
    end
end)

# block kernel 66
# arguments: ##active#13913_in_dense#13966 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_alt#13975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13913_in_alt#13975, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7951d5de62dc42bb94782f005a97f4a5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v0[])
        return v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 67
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13924 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, #D_bucket#13873, #D_reached#13893, #G_H#13878, #G_L#13875, #bucket#13889, #delta#13871, #init_arg#13924, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_7f2b001aa6194293a22964226547fdf1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9 .= Inf
        for v18 = 1:v10
            v9[v18] <<Finch.initwrite(Inf)>>= v0[v18]
        end
        return v9,v0,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 68
# arguments: #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#13924 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#13890 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13897 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_nnz_count#14001 :: FiberTensorFType(ElementLevelFType(fv=0)), ##bucket#13889_local#16923 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13872_local#16926 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13871_local#16929 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13890_local#16932 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ###D_reached_heavy#13895_nnz_count#14001_local#16935 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, #D_bucket#13873, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13915, #bucket#13889, #condition#13897, #delta#13871, #init_arg#13924, #start#13872, D, ##D_reached_heavy#13895_nnz_count#14001
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_0c6a90ea42e84d059b6a5e6dd4ad74a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v22)
        v15 .= 0
        v15[] := v3[]
        v16 .= Inf
        v16[] := v4[]
        v17 .= 0.0
        v17[] := v5[]
        v11 .= Inf
        for v30 = 1:v20
            let v31 = v0[v30]
                if !isequal(v31,Inf)
                    for v32 = 1:v22
                        v11[v32] <<min>>= (v31 + v1[v32,v30])
                    end
                end
            end
        end
        v19 .= 0
        for v33 = 1:v22
            let v34 = v11[v33]
                v19[] += !isequal(v34,Inf)
                v2[v33] <<min>>= v34
            end
        end
        v15[] += 1
        v18 .= 0
        for v35 = 1:v22
            let v36 = v2[v35]
                v18[] += Finch.and((v36 >= (v16[] + (v15[] * v17[]))),!isequal(v36,Inf))
            end
        end
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= (v18[] > 0)
        v3 .= 0
        v3[] := v15[]
        v14 .= 0
        v14[] := v19[]
        return v6,v0,v7,v11,v1,v8,v9,v3,v13,v5,v10,v4,v2,v14
    end
end)

# block kernel 69
# arguments: ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13897 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, #D_bucket#13873, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #condition#13897, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_011337ef51c54f19ba3d448f705f004f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14[] := true
        return v0,v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 70
# arguments: ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13897 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #condition#13897, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ea0c6f7dff7d4454a0fcb1e7d6b36581(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16[] := true
        return v0,v1,v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 71
# arguments: #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5e9dd9c30c794a8182cf8520469b3a80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15[] := (v0[] + (v1[] * v2[]))
        v16[] := (v0[] + ((v1[] + 1) * v2[]))
        v17[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v1,v17,v2,v16,v15,v0,v14
    end
end)

# block kernel 72
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ##lo#13891_local#17159 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13892_local#17162 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13904_local#17165 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ###D_reached#13893_nnz_count#13955_local#17168 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_dense#13978, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Scalar{0.0, Float64}(0.0)
        v25 = Finch.Scalar{0.0, Float64}(0.0)
        v26 = Finch.Scalar{false, Bool}(false)
        v27 = Finch.Scalar{0, Int64}(0)
        v28 = 1
    Finch.@finch_kernel function kernel_8d6ab087e0b340049344a0b56d589621(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24,v25,v26,v27,v28)
        v24 .= 0.0
        v24[] := v1[]
        v25 .= 0.0
        v25[] := v2[]
        v16 .= Inf
        v17 .= Inf
        for v45 = 1:v28
            let v46 = v0[v45]
                v16[v45] <<Finch.initwrite(Inf)>>= v46
                v17[v45] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v46 >= v24[]),(v46 < v25[])),v46,Inf)
            end
        end
        v18 .= Inf
        v19 .= Inf
        for v47 = 1:v28
            let v48 = v17[v47]
                v18[v47] <<Finch.initwrite(Inf)>>= v48
                if !isequal(v48,Inf)
                    for v49 = 1:v28
                        v19[v49] <<min>>= (v48 + v3[v49,v47])
                    end
                end
            end
        end
        v27 .= 0
        for v50 = 1:v28
            let v51 = v19[v50]
                v27[] += !isequal(v51,Inf)
                v0[v50] <<min>>= v51
            end
        end
        v26 .= false
        for v52 = 1:v28
            v26[] |= !isequal(v0[v52],v16[v52])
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13891_local#17230 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13892_local#17233 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = 1
    Finch.@finch_kernel function kernel_538f32d6cc2d49b8aee72d6cd7af7d48(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v20 .= 0.0
        v20[] := v1[]
        v21 .= 0.0
        v21[] := v2[]
        v18 .= Inf
        v19 .= Inf
        for v39 = 1:v22
            let v40 = v0[v39]
                v18[v39] <<Finch.initwrite(Inf)>>= v40
                v19[v39] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v40 >= v20[]),(v40 < v21[])),v40,Inf)
            end
        end
        return v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v2,v1,v17,v0
    end
end)

# block kernel 74
# arguments: ###active#13913_alt#13987_size#13992 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13913_size#13991 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_est#13993 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13913_use_dense#13990 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_use_dense#13990, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_792b28886172430ba3d45b5cc17fe9d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := min(v0[],v1[])
        v23[] := (v22[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v23,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 75
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13913_nnz_count#13967 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13913_nnz_count#13967_local#17411 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##active#13913_nnz_count#13967
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v20 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v21 = Finch.Scalar{0, Int64}(0)
        v22 = 1
    Finch.@finch_kernel function kernel_a4f62fbad2964b4f8d906c03a0db7150(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= 0
        for v39 = 1:v22
            let v40 = v1[v39]
                let v41 = v0[v39]
                    v19[v39] := !isequal(v41,v40)
                    v21[] += !isequal(!isequal(v41,v40),false)
                end
            end
        end
        v20 .= 0
        v20[] := v21[]
        return v0,v2,v3,v4,v5,v6,v1,v7,v8,v9,v10,v11,v19,v12,v13,v14,v15,v16,v17,v18,v20
    end
end)

# block kernel 76
# arguments: ##active#13913_stored#13994 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13913_size#13995 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13990 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_to_sparse#13996 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_to_sparse#13996, ##active#13913_use_dense#13990, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_dcf63bfa37a2491485a12c9628e551f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v22[] := (v0[] > (0.04 * v1[]))
        v23 .= false
        v23[] <<Finch.initwrite(false)>>= !(v22[])
        return v2,v3,v4,v5,v6,v23,v22,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 77
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13990 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_use_dense#13990, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_f65e89999f314b3dacd5d13a9b171cb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v38 = 1:v21
            let v39 = v0[v38]
                if !isequal(v39,false)
                    v20[v38] <<Finch.initwrite(false)>>= v39
                end
            end
        end
        return v1,v2,v3,v4,v20,v5,v6,v7,v8,v9,v10,v11,v12,v0,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 78
# arguments: ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_use_dense#13990 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_use_dense#13990, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v21 = 1
    Finch.@finch_kernel function kernel_47efae41c03e4fbda2e5f9d2c0163918(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20 .= false
        for v38 = 1:v21
            let v39 = v1[v38]
                let v40 = v0[v38]
                    if !isequal(!isequal(v40,v39),false)
                        v20[v38] <<Finch.initwrite(false)>>= !isequal(v40,v39)
                    end
                end
            end
        end
        return v0,v2,v3,v4,v20,v5,v6,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 79
# arguments: ##active#13913_use_dense#13990 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13913_use_dense#13990, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_abba588cadc746419c589fa9c4b7f26d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v21 .= false
        v21[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v21,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 80
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_bc72cf9015c44dd68d5842d6dd488262(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v38 = 1:v21
            if v0[v38]
                v2[v38] := v1[v38]
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v1,v9,v10,v11,v12,v13,v0,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 81
# arguments: ###D_reached#13893_alt#13976_size#13981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_size#13980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_est#13982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_fa2245af2d0949bbb8ad495b4c8e810c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := min(v0[],v1[])
        v24[] := (v23[] > (0.04 * v1[]))
        return v2,v3,v4,v24,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 82
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13893_nnz_count#13955_local#17974 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_d73397cd4503497495c30fa93325f429(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v26)
        v20 .= Inf
        for v40 = 1:v23
            let v41 = v1[v40]
                let v42 = v0[v40]
                    if !isequal(v42,false)
                        if !isequal(v41,Inf)
                            for v43 = 1:v26
                                v20[v43] <<min>>= (ifelse(v42,0,Inf) + v41 + v2[v43,v40])
                            end
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v44 = 1:v26
            v22[] += !isequal(v20[v44],Inf)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v7,v8,v9,v1,v10,v20,v11,v12,v2,v0,v13,v14,v15,v16,v17,v18,v19,v21
    end
end)

# block kernel 83
# arguments: ##D_reached#13893_stored#13983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13893_size#13984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_to_sparse#13985 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_to_sparse#13985, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v23 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v24 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a4c89774f4584a6e926059eba2a52311(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23[] := (v0[] > (0.04 * v1[]))
        v24 .= false
        v24[] <<Finch.initwrite(false)>>= !(v23[])
        return v2,v3,v4,v24,v23,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22
    end
end)

# block kernel 84
# arguments: #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
    Finch.@finch_kernel function kernel_fc720ca5decd419ebbef52b554c0c7b8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v21 .= Inf
        for v39 = 1:v22
            let v40 = v0[v39]
                if !isequal(v40,Inf)
                    v21[v39] <<Finch.initwrite(Inf)>>= v40
                end
            end
        end
        return v1,v2,v21,v3,v4,v5,v6,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 85
# arguments: #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_b8850f0db745457b96351dfc175adc79(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v25)
        v21 .= Inf
        for v39 = 1:v22
            let v40 = v1[v39]
                let v41 = v0[v39]
                    if !isequal(v41,false)
                        if !isequal(v40,Inf)
                            for v42 = 1:v25
                                let v43 = v2[v42,v39]
                                    if !isequal((ifelse(v41,0,Inf) + v40 + v43),Inf)
                                        v21[v42] <<min>>= (ifelse(v41,0,Inf) + v40 + v43)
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
# arguments: ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = 1
    Finch.@finch_kernel function kernel_b41db04b75734d9db061874f787b1ade(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        for v38 = 1:v21
            if v0[v38]
                v2[v38] := v1[v38]
            end
        end
        return v2,v3,v4,v5,v0,v6,v7,v1,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20
    end
end)

# block kernel 87
# arguments: ###D_reached#13893_alt#13976_size#13981 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_size#13980 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_est#13982 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_fa2245af2d0949bbb8ad495b4c8e810c

# block kernel 88
# arguments: ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_nnz_count#13955 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13893_nnz_count#13955_local#18300 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D, ##D_reached#13893_nnz_count#13955
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v19 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
        v26 = 1
    Finch.@finch_kernel function kernel_5a25ebedd9f84a3284fd36a922f92ecb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v26)
        v20 .= Inf
        for v40 = 1:v23
            let v41 = v1[v40]
                let v42 = v0[v40]
                    if !isequal(v42,false)
                        if !isequal(v41,Inf)
                            for v43 = 1:v26
                                v20[v43] <<min>>= (ifelse(v42,0,Inf) + v41 + v2[v43,v40])
                            end
                        end
                    end
                end
            end
        end
        v22 .= 0
        for v44 = 1:v26
            v22[] += !isequal(v20[v44],Inf)
        end
        v21 .= 0
        v21[] := v22[]
        return v3,v4,v5,v6,v0,v7,v8,v1,v9,v20,v10,v11,v2,v12,v13,v14,v15,v16,v17,v18,v19,v21
    end
end)

# block kernel 89
# arguments: ##D_reached#13893_stored#13983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#13893_size#13984 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13893_to_sparse#13985 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_to_sparse#13985, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_a4c89774f4584a6e926059eba2a52311

# block kernel 90
# arguments: #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
# reuses kernel_fc720ca5decd419ebbef52b554c0c7b8

# block kernel 91
# arguments: ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v20 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v21 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v22 = 1
        v25 = 1
    Finch.@finch_kernel function kernel_5b76be2cf8344ad790fb2d6856b739c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v25)
        v21 .= Inf
        for v39 = 1:v22
            let v40 = v1[v39]
                let v41 = v0[v39]
                    if !isequal(v41,false)
                        if !isequal(v40,Inf)
                            for v42 = 1:v25
                                let v43 = v2[v42,v39]
                                    if !isequal((ifelse(v41,0,Inf) + v40 + v43),Inf)
                                        v21[v42] <<min>>= (ifelse(v41,0,Inf) + v40 + v43)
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
# arguments: ##D_reached#13893_use_dense#13979 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_dense#13978, ##D_reached#13893_use_dense#13979, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v21 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7bfffc242824044ad2b0a9f9257ad8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v22 .= false
        v22[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v22,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21
    end
end)

# block kernel 93
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_dense#13978, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = 1
    Finch.@finch_kernel function kernel_731fb42fd4f741e2bbf7a5852e1f74f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v39 = 1:v22
            v0[v39] <<min>>= v1[v39]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v1,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0
    end
end)

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_dense#13978, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_prev#13905, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = 1
    Finch.@finch_kernel function kernel_e3560794c14445699f4def06175ba82a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        for v39 = 1:v22
            v0[v39] <<min>>= v1[v39]
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v0
    end
end)

# block kernel 95
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13905 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13912 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13893 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13892 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13891 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13904 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13904_local#18683 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13873_prev#13912, ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_dense#13978, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_reached#13893, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #changed#13904, #delta#13871, #hi#13892, #lo#13891, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v20 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v21 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v22 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v23 = Finch.Scalar{false, Bool}(false)
        v24 = 1
    Finch.@finch_kernel function kernel_d2579266278d4b93aa57a81192c228ad(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23,v24)
        v23 .= false
        for v41 = 1:v24
            v23[] |= !isequal(v0[v41],v1[v41])
        end
        v22 .= false
        v22[] := v23[]
        return v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v22,v18,v19,v20,v21,v0
    end
end)

# block kernel 96
# arguments: ##D_reached#13893_in_dense#13978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_in_alt#13986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached#13893_in_alt#13986, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_dense#13989, ##active#13915_alt#14010, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ba3d7fa7f7364e8eac09ce579eb2a510(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 97
# arguments: ##active#13913_in_dense#13989 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13913_in_alt#13997 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13913_in_alt#13997, ##active#13915_alt#14010, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_ec1b84d5cf7b408489161f959e0c9d0d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 98
# arguments: ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13913_nnz_count#13967 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13913_nnz_count#13967_local#18781 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D, ##active#13913_nnz_count#13967
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_468464a07b064946b6198aeac50c753d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= false
        v16 .= 0
        for v31 = 1:v17
            let v32 = v0[v31]
                v14[v31] <<Finch.initwrite(false)>>= v32
                v16[] += !isequal(v32,false)
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v1,v2,v3,v0,v4,v5,v6,v7,v8,v14,v9,v10,v11,v12,v13,v15
    end
end)

# block kernel 99
# arguments: ###active#13915_alt#14010_size#14016 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13915_size#14015 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_est#14017 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13915_use_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_use_dense#14014, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e6c47c07bf9742aa9c13788a737d81c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 100
# arguments: ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13915_nnz_count#14013 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13915_nnz_count#14013_local#18883 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D, ##active#13915_nnz_count#14013
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_117bc635cf2d4953b0e70b5773ecb985(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= 0
        for v31 = 1:v17
            let v32 = v1[v31]
                let v33 = v0[v31]
                    v14[v31] := !isequal(v33,v32)
                    v16[] += !isequal(!isequal(v33,v32),false)
                end
            end
        end
        v15 .= 0
        v15[] := v16[]
        return v0,v2,v3,v4,v5,v1,v6,v7,v8,v9,v14,v10,v11,v12,v13,v15
    end
end)

# block kernel 101
# arguments: ##active#13915_stored#14018 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13915_size#14019 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_use_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_to_sparse#14020 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_to_sparse#14020, ##active#13915_use_dense#14014, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_714222c836f54c9b9c0f0a3c720ba6c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 102
# arguments: #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_use_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_use_dense#14014, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_70ad533a5b714b5286a6ee9cb0ff4e07(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v30 = 1:v16
            let v31 = v0[v30]
                if !isequal(v31,false)
                    v15[v30] <<Finch.initwrite(false)>>= v31
                end
            end
        end
        return v1,v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v0,v11,v12,v13,v14
    end
end)

# block kernel 103
# arguments: ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_use_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_use_dense#14014, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_ae50c37ddfe7462db28d97b46323eeb7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= false
        for v30 = 1:v16
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(!isequal(v32,v31),false)
                        v15[v30] <<Finch.initwrite(false)>>= !isequal(v32,v31)
                    end
                end
            end
        end
        return v0,v2,v3,v4,v15,v5,v1,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 104
# arguments: ##active#13915_use_dense#14014 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, ##active#13915_use_dense#14014, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_98cf5acf2fec4fc49a8b3a1cf4b8cdef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 105
# arguments: #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_1d835476bab2435dbdbcf4f00ab4f5fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v30 = 1:v16
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v2,v3,v4,v5,v6,v7,v1,v8,v9,v10,v11,v0,v12,v13,v14,v15
    end
end)

# block kernel 106
# arguments: ###D_reached_heavy#13895_alt#13998_size#14004 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#13895_size#14003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_est#14005 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_da6910885fbb4966b4ba53cf0b176bda(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 107
# arguments: #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_nnz_count#14001 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#13895_nnz_count#14001_local#19329 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D, ##D_reached_heavy#13895_nnz_count#14001
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a8a821c6493d404d9c2f9a63a89772b7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21)
        v15 .= Inf
        for v32 = 1:v18
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if !isequal(v34,false)
                        if !isequal(v33,Inf)
                            for v35 = 1:v21
                                v15[v35] <<min>>= (ifelse(v34,0,Inf) + v33 + v2[v35,v32])
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v36 = 1:v21
            v17[] += !isequal(v15[v36],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v7,v8,v1,v15,v2,v9,v10,v0,v11,v12,v13,v14,v16
    end
end)

# block kernel 108
# arguments: ##D_reached_heavy#13895_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#13895_size#14007 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_to_sparse#14008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_to_sparse#14008, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a2524e84c1d241b7a9c09fdc45a44dd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 109
# arguments: #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_5dea6a71c2714fcfad412bf4701e30c2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v31 = 1:v17
            let v32 = v0[v31]
                if !isequal(v32,Inf)
                    v16[v31] <<Finch.initwrite(Inf)>>= v32
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 110
# arguments: #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_1abe33810a304473b8674ec7a5a5599b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v16 .= Inf
        for v31 = 1:v17
            let v32 = v1[v31]
                let v33 = v0[v31]
                    if !isequal(v33,false)
                        if !isequal(v32,Inf)
                            for v34 = 1:v20
                                let v35 = v2[v34,v31]
                                    if !isequal((ifelse(v33,0,Inf) + v32 + v35),Inf)
                                        v16[v34] <<min>>= (ifelse(v33,0,Inf) + v32 + v35)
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
# arguments: ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = 1
    Finch.@finch_kernel function kernel_c7773a97e1cf4635b7540626fa5f8793(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v30 = 1:v16
            if v0[v30]
                v2[v30] := v1[v30]
            end
        end
        return v2,v3,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 112
# arguments: ###D_reached_heavy#13895_alt#13998_size#14004 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#13895_size#14003 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_est#14005 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
# reuses kernel_da6910885fbb4966b4ba53cf0b176bda

# block kernel 113
# arguments: ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_nnz_count#14001 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached_heavy#13895_nnz_count#14001_local#19590 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D, ##D_reached_heavy#13895_nnz_count#14001
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v21 = 1
    Finch.@finch_kernel function kernel_a4b59d17123e43a2b35185d83fead3e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v21)
        v15 .= Inf
        for v32 = 1:v18
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if !isequal(v34,false)
                        if !isequal(v33,Inf)
                            for v35 = 1:v21
                                v15[v35] <<min>>= (ifelse(v34,0,Inf) + v33 + v2[v35,v32])
                            end
                        end
                    end
                end
            end
        end
        v17 .= 0
        for v36 = 1:v21
            v17[] += !isequal(v15[v36],Inf)
        end
        v16 .= 0
        v16[] := v17[]
        return v3,v4,v5,v6,v0,v7,v1,v15,v2,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 114
# arguments: ##D_reached_heavy#13895_stored#14006 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached_heavy#13895_size#14007 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached_heavy#13895_to_sparse#14008 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_to_sparse#14008, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
# reuses kernel_a2524e84c1d241b7a9c09fdc45a44dd6

# block kernel 115
# arguments: #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
# reuses kernel_5dea6a71c2714fcfad412bf4701e30c2

# block kernel 116
# arguments: ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_39c0a5c6b14b4c72b16d06da7ddd55bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v20)
        v16 .= Inf
        for v31 = 1:v17
            let v32 = v1[v31]
                let v33 = v0[v31]
                    if !isequal(v33,false)
                        if !isequal(v32,Inf)
                            for v34 = 1:v20
                                let v35 = v2[v34,v31]
                                    if !isequal((ifelse(v33,0,Inf) + v32 + v35),Inf)
                                        v16[v34] <<min>>= (ifelse(v33,0,Inf) + v32 + v35)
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
# arguments: ##D_reached_heavy#13895_use_dense#14002 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, ##D_reached_heavy#13895_use_dense#14002, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_513e64489d9448939004944a5c84528d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 118
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_9b1b3877474b47c3b61326f4ab1dca80(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v31 = 1:v17
            v0[v31] <<min>>= v1[v31]
        end
        return v2,v3,v4,v5,v6,v7,v8,v9,v1,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 119
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = 1
    Finch.@finch_kernel function kernel_d65caf2ab6c64f36b82cbc68413cb03b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v31 = 1:v17
            v0[v31] <<min>>= v1[v31]
        end
        return v2,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v0
    end
end)

# block kernel 120
# arguments: #bucket#13889 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13872 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13873_prev#13914 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13893_alt#13976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_alt#13998 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13913_alt#13987 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_alt#14010 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13873 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13895 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13878 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13875 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13913 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13915 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining#13890 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13897 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13889_local#19897 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13872_local#19900 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13871_local#19903 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13890_local#19906 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13873_prev#13914, ##D_reached#13893_alt#13976, ##D_reached_heavy#13895_alt#13998, ##D_reached_heavy#13895_in_dense#14000, ##active#13913_alt#13987, ##active#13915_alt#14010, ##active#13915_in_dense#14012, #D_bucket#13873, #D_reached_heavy#13895, #G_H#13878, #G_L#13875, #active#13913, #active#13915, #bucket#13889, #condition#13897, #delta#13871, #start#13872, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = Finch.Scalar{Inf, Float64}(Inf)
        v21 = Finch.Scalar{0.0, Float64}(0.0)
        v22 = Finch.Scalar{0, Int64}(0)
        v23 = 1
    Finch.@finch_kernel function kernel_b928a5b1a69247ca902155e4f9f93a13(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
        v19 .= 0
        v19[] := v0[]
        v20 .= Inf
        v20[] := v2[]
        v21 .= 0.0
        v21[] := v3[]
        v19[] += 1
        v22 .= 0
        for v37 = 1:v23
            let v38 = v1[v37]
                v22[] += Finch.and((v38 >= (v20[] + (v19[] * v21[]))),!isequal(v38,Inf))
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
# arguments: ##D_reached_heavy#13895_in_dense#14000 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached_heavy#13895_in_alt#14009 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_reached_heavy#13895_in_alt#14009, ##active#13915_in_dense#14012, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8eb66f17152d4e9db1a02e743912bdd3(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v3,v1,v2
    end
end)

# block kernel 122
# arguments: ##active#13915_in_dense#14012 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13915_in_alt#14021 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13915_in_alt#14021, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_868ef252646349c5baef0fc34fbb482f(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 123
# arguments: #init_arg#13909 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13907 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13907, #init_arg#13909, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e66d321e13b648febb76def72ce101a3(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 124
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13909 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#13916, #init_arg#13909, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
    Finch.@finch_kernel function kernel_84fea5c75d3a4ab8b89074dd048cb6ae(v0,v1,v2,v3,v4)
        v3 .= Inf
        for v8 = 1:v4
            v3[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        return v3,v1,v0,v2
    end
end)

# block kernel 125
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13907 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_nnz_count#14025 :: FiberTensorFType(ElementLevelFType(fv=0)), ##changed#13907_local#19965 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool), ##D_new_nnz_count#14025_local#19968 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: #D_prev#13916, #active#13917, #changed#13907, D, D_new, G, #D_new_nnz_count#14025
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_8b675c32f9864b38ac82e11d3217102e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v4 .= Inf
        for v15 = 1:v9
            let v16 = v0[v15]
                if !isequal(v16,Inf)
                    for v17 = 1:v9
                        v4[v17] <<min>>= (v16 + v1[v17,v15])
                    end
                end
            end
        end
        v8 .= 0
        for v18 = 1:v9
            let v19 = v4[v18]
                v8[] += !isequal(v19,Inf)
                v0[v18] <<min>>= v19
            end
        end
        v7 .= false
        for v20 = 1:v9
            v7[] |= !isequal(v0[v20],v2[v20])
        end
        v5 .= false
        v5[] := v7[]
        v6 .= 0
        v6[] := v8[]
        return v2,v3,v5,v0,v4,v1,v6
    end
end)

# block kernel 126
# arguments: #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#13907 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_alt#14022, #D_new_in_dense#14024, #D_prev#13916, #active#13917, #changed#13907, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_179e267443bf4114923b2ccd4a6a1e1a(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

# block kernel 127
# arguments: ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#13907 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_in_dense#14024, #D_prev#13916, #active#13917, #changed#13907, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_97aa51bb0f704e58a8dfd1092ec9c8ed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 128
# arguments: ###active#13917_alt#14034_size#14040 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_size#14039 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_est#14041 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_use_dense#14038, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c5190613c05340189888271f3a4e9b24(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min(v0[],v1[])
        v10[] := (v9[] > (0.04 * v1[]))
        return v2,v10,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 129
# arguments: #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13917_nnz_count#14037 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13917_nnz_count#14037_local#20086 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13917_alt#14034, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G, ##active#13917_nnz_count#14037
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_a094104baff64ff2b6deb85a5ae99ac7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= 0
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    v6[v17] := !isequal(v19,v18)
                    v8[] += !isequal(!isequal(v19,v18),false)
                end
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v2,v3,v0,v6,v1,v4,v5,v7
    end
end)

# block kernel 130
# arguments: ##active#13917_stored#14042 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13917_size#14043 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13917_to_sparse#14044 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_to_sparse#14044, ##active#13917_use_dense#14038, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73416d65f9b7478f9127d06c34b14e09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := (v0[] > (0.04 * v1[]))
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= !(v9[])
        return v2,v10,v9,v3,v4,v5,v6,v7,v8
    end
end)

# block kernel 131
# arguments: #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13917_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#13917_alt#14034, ##active#13917_use_dense#14038, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_ae71e92a06b7433992e28031302970ef(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,false)
                    v7[v16] <<Finch.initwrite(false)>>= v17
                end
            end
        end
        return v7,v1,v2,v3,v0,v4,v5,v6
    end
end)

# block kernel 132
# arguments: #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#13917_alt#14034, ##active#13917_use_dense#14038, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = 1
    Finch.@finch_kernel function kernel_6df396de8ff344da934074c0ca0b255e(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7 .= false
        for v16 = 1:v8
            let v17 = v1[v16]
                let v18 = v0[v16]
                    if !isequal(!isequal(v18,v17),false)
                        v7[v16] <<Finch.initwrite(false)>>= !isequal(v18,v17)
                    end
                end
            end
        end
        return v7,v2,v3,v0,v4,v1,v5,v6
    end
end)

# block kernel 133
# arguments: ##active#13917_use_dense#14038 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, ##active#13917_use_dense#14038, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_963b8c73fb19491ea666d2bb02d77034(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= v0[]
        return v1,v8,v0,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 134
# arguments: #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
    Finch.@finch_kernel function kernel_c68b00763dcd46a9a25d252b161191cd(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        for v16 = 1:v8
            if v0[v16]
                v2[v16] := v1[v16]
            end
        end
        return v3,v4,v5,v2,v0,v1,v6,v7
    end
end)

# block kernel 135
# arguments: ##D_new_alt#14022_size#14028 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#14027 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#14029 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_689881870d7b40deadebb2fbcb40c0bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(v0[],v1[])
        v11[] := (v10[] > (0.04 * v1[]))
        return v2,v3,v4,v11,v5,v6,v7,v8,v9
    end
end)

# block kernel 136
# arguments: #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_nnz_count#14025 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#14025_local#20334 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G, #D_new_nnz_count#14025
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_71c77da0423d4e73baf9221eb9514242(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v7 .= Inf
        for v18 = 1:v10
            let v19 = v1[v18]
                let v20 = v0[v18]
                    if !isequal(v20,false)
                        if !isequal(v19,Inf)
                            for v21 = 1:v13
                                v7[v21] <<min>>= (ifelse(v20,0,Inf) + v19 + v2[v21,v18])
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v22 = 1:v13
            v9[] += !isequal(v7[v22],Inf)
        end
        v8 .= 0
        v8[] := v9[]
        return v3,v4,v5,v6,v0,v1,v7,v2,v8
    end
end)

# block kernel 137
# arguments: #D_new_stored#14030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#14031 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#14032 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_to_sparse#14032, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v11 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7330829d36e54bf2b3d750c0f547f4cc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := (v0[] > (0.04 * v1[]))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v2,v3,v4,v11,v10,v5,v6,v7,v8,v9
    end
end)

# block kernel 138
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
    Finch.@finch_kernel function kernel_5042a5b545c84816a09037bd3e86d1b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v0[v17]
                if !isequal(v18,Inf)
                    v8[v17] <<Finch.initwrite(Inf)>>= v18
                end
            end
        end
        return v1,v2,v8,v3,v4,v5,v6,v0,v7
    end
end)

# block kernel 139
# arguments: #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_c8136f70273047e89da1b78ef5bb5215(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    if !isequal(v19,false)
                        if !isequal(v18,Inf)
                            for v20 = 1:v12
                                let v21 = v2[v20,v17]
                                    if !isequal((ifelse(v19,0,Inf) + v18 + v21),Inf)
                                        v8[v20] <<min>>= (ifelse(v19,0,Inf) + v18 + v21)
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
# arguments: ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
    Finch.@finch_kernel function kernel_47c71ebeff744d35ba18e2615fdf701b(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        for v16 = 1:v8
            if v0[v16]
                v2[v16] := v1[v16]
            end
        end
        return v0,v3,v4,v2,v5,v1,v6,v7
    end
end)

# block kernel 141
# arguments: ##D_new_alt#14022_size#14028 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_size#14027 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_est#14029 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
# reuses kernel_689881870d7b40deadebb2fbcb40c0bc

# block kernel 142
# arguments: ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_nnz_count#14025 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_nnz_count#14025_local#20485 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_prev#13916, #active#13917, D, D_new, G, #D_new_nnz_count#14025
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2029b3c472ff4723b103df1a5a0197e3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v13)
        v7 .= Inf
        for v18 = 1:v10
            let v19 = v1[v18]
                let v20 = v0[v18]
                    if !isequal(v20,false)
                        if !isequal(v19,Inf)
                            for v21 = 1:v13
                                v7[v21] <<min>>= (ifelse(v20,0,Inf) + v19 + v2[v21,v18])
                            end
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v22 = 1:v13
            v9[] += !isequal(v7[v22],Inf)
        end
        v8 .= 0
        v8[] := v9[]
        return v0,v3,v4,v5,v6,v1,v7,v2,v8
    end
end)

# block kernel 143
# arguments: #D_new_stored#14030 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_size#14031 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_to_sparse#14032 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_to_sparse#14032, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
# reuses kernel_7330829d36e54bf2b3d750c0f547f4cc

# block kernel 144
# arguments: D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
# reuses kernel_5042a5b545c84816a09037bd3e86d1b2

# block kernel 145
# arguments: ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_874b682358ac4132a1cf363c37a4f384(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v12)
        v8 .= Inf
        for v17 = 1:v9
            let v18 = v1[v17]
                let v19 = v0[v17]
                    if !isequal(v19,false)
                        if !isequal(v18,Inf)
                            for v20 = 1:v12
                                let v21 = v2[v20,v17]
                                    if !isequal((ifelse(v19,0,Inf) + v18 + v21),Inf)
                                        v8[v20] <<min>>= (ifelse(v19,0,Inf) + v18 + v21)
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
# arguments: #D_new_use_dense#14026 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_in_dense#14024, #D_new_use_dense#14026, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_02dd58bd0f51438f914d11ad496e3b39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v9,v0,v4,v5,v6,v7,v8
    end
end)

# block kernel 147
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_in_dense#14024, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_138deedcb841450eb939b76cb9d228a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            v0[v17] <<min>>= v1[v17]
        end
        return v2,v3,v4,v5,v6,v7,v0,v1,v8
    end
end)

# block kernel 148
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_in_dense#14024, #D_prev#13916, #active#13917, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_28cd8f42b563413693361886a106d06b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v17 = 1:v9
            v0[v17] <<min>>= v1[v17]
        end
        return v2,v3,v1,v4,v5,v6,v0,v7,v8
    end
end)

# block kernel 149
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13916 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_alt#14034 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_alt#14022 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13917 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13907 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13907_local#20658 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#13917_alt#14034, ##active#13917_in_dense#14036, #D_new_alt#14022, #D_new_in_dense#14024, #D_prev#13916, #active#13917, #changed#13907, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = 1
    Finch.@finch_kernel function kernel_618bd9b6daf2473e8f74301d24727a90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10 .= false
        for v19 = 1:v11
            v10[] |= !isequal(v0[v19],v1[v19])
        end
        v9 .= false
        v9[] := v10[]
        return v2,v3,v4,v5,v1,v6,v9,v0,v7,v8
    end
end)

# block kernel 150
# arguments: #D_new_in_dense#14024 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_in_alt#14033 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_in_dense#14036, #D_new_in_alt#14033, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_83f50f3f34864ae89aba1e73f41d77f6(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

# block kernel 151
# arguments: ##active#13917_in_dense#14036 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13917_in_alt#14045 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13917_in_alt#14045, D
# reuses kernel_868ef252646349c5baef0fc34fbb482f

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
glam_alloc_7(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1)))
glam_alloc_8(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function sssp(G, source)
    local nG0, D, _ok_13899, _condition_13900, __ok_13899_local_14061, _delta_13871, _start_13872, __start_13872_local_14076, _init_arg_13874, _D_bucket_13873, _ok_13881, _condition_13898, __delta_13871_local_14101, __ok_13881_local_14104, _D_reached_13886, __D_reached_13886_nnz_count_13931, _bucket_13882, _remaining_13883, _condition_13888, _init_arg_13918, _active_13911, __active_13911_nnz_count_13943, _init_arg_13929, __D_reached_13886_alt_13928, _init_arg_13941, __active_13911_alt_13940, _lo_13884, _hi_13885, _changed_13901, _D_prev_13902, __D_reached_13886_in_dense_13930, __active_13911_in_dense_13942, __lo_13884_local_14239, __hi_13885_local_14242, __changed_13901_local_14245, ___D_reached_13886_nnz_count_13931_local_14248, __D_bucket_13873_prev_13910, __lo_13884_local_14330, __hi_13885_local_14333, __active_13911_size_13945, ___active_13911_alt_13940_size_13946, __active_13911_est_13947, __active_13911_use_dense_13944, ___active_13911_nnz_count_13943_local_14451, __active_13911_stored_13948, __active_13911_size_13949, __active_13911_to_sparse_13950, __D_reached_13886_size_13933, ___D_reached_13886_alt_13928_size_13934, __D_reached_13886_est_13935, __D_reached_13886_use_dense_13932, ___D_reached_13886_nnz_count_13931_local_14840, __D_reached_13886_stored_13936, __D_reached_13886_size_13937, __D_reached_13886_to_sparse_13938, ___D_reached_13886_nnz_count_13931_local_15065, __changed_13901_local_15319, __D_reached_13886_in_alt_13939, __active_13911_in_alt_13951, ___active_13911_nnz_count_13943_local_15373, __bucket_13882_local_14278, __start_13872_local_14281, __delta_13871_local_14284, __remaining_13883_local_14287, _G_L_13875, _G_H_13878, __delta_13871_local_14135, _D_reached_13893, __D_reached_13893_nnz_count_13955, _bucket_13889, _remaining_13890, _condition_13897, _lo_13891, _hi_13892, _changed_13904, _D_prev_13905, __lo_13891_local_15461, __hi_13892_local_15464, _init_arg_13922, __D_bucket_13873_prev_13912, _active_13913, __active_13913_nnz_count_13967, __changed_13904_local_15545, ___D_reached_13893_nnz_count_13955_local_15548, _init_arg_13953, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, _init_arg_13965, __active_13913_alt_13964, __active_13913_in_dense_13966, __lo_13891_local_15680, __hi_13892_local_15683, __active_13913_size_13969, ___active_13913_alt_13964_size_13970, __active_13913_est_13971, __active_13913_use_dense_13968, ___active_13913_nnz_count_13967_local_15813, __active_13913_stored_13972, __active_13913_size_13973, __active_13913_to_sparse_13974, __D_reached_13893_size_13957, ___D_reached_13893_alt_13952_size_13958, __D_reached_13893_est_13959, __D_reached_13893_use_dense_13956, ___D_reached_13893_nnz_count_13955_local_16241, __D_reached_13893_stored_13960, __D_reached_13893_size_13961, __D_reached_13893_to_sparse_13962, ___D_reached_13893_nnz_count_13955_local_16492, __changed_13904_local_16785, __D_reached_13893_in_alt_13963, ___D_reached_13893_nnz_count_13955_local_16819, __active_13913_in_alt_13975, _init_arg_13924, __D_bucket_13873_prev_13914, _active_13915, __active_13915_nnz_count_14013, _D_reached_heavy_13895, __D_reached_heavy_13895_nnz_count_14001, __bucket_13889_local_16923, __start_13872_local_16926, __delta_13871_local_16929, __remaining_13890_local_16932, ___D_reached_heavy_13895_nnz_count_14001_local_16935, _init_arg_13999, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, _init_arg_14011, __active_13915_alt_14010, __active_13915_in_dense_14012, _init_arg_13977, __D_reached_13893_alt_13976, _init_arg_13988, __active_13913_alt_13987, __D_reached_13893_in_dense_13978, __active_13913_in_dense_13989, __lo_13891_local_17159, __hi_13892_local_17162, __changed_13904_local_17165, ___D_reached_13893_nnz_count_13955_local_17168, __lo_13891_local_17230, __hi_13892_local_17233, __active_13913_size_13991, ___active_13913_alt_13987_size_13992, __active_13913_est_13993, __active_13913_use_dense_13990, ___active_13913_nnz_count_13967_local_17411, __active_13913_stored_13994, __active_13913_size_13995, __active_13913_to_sparse_13996, __D_reached_13893_size_13980, ___D_reached_13893_alt_13976_size_13981, __D_reached_13893_est_13982, __D_reached_13893_use_dense_13979, ___D_reached_13893_nnz_count_13955_local_17974, __D_reached_13893_stored_13983, __D_reached_13893_size_13984, __D_reached_13893_to_sparse_13985, ___D_reached_13893_nnz_count_13955_local_18300, __changed_13904_local_18683, __D_reached_13893_in_alt_13986, __active_13913_in_alt_13997, ___active_13913_nnz_count_13967_local_18781, __active_13915_size_14015, ___active_13915_alt_14010_size_14016, __active_13915_est_14017, __active_13915_use_dense_14014, ___active_13915_nnz_count_14013_local_18883, __active_13915_stored_14018, __active_13915_size_14019, __active_13915_to_sparse_14020, __D_reached_heavy_13895_size_14003, ___D_reached_heavy_13895_alt_13998_size_14004, __D_reached_heavy_13895_est_14005, __D_reached_heavy_13895_use_dense_14002, ___D_reached_heavy_13895_nnz_count_14001_local_19329, __D_reached_heavy_13895_stored_14006, __D_reached_heavy_13895_size_14007, __D_reached_heavy_13895_to_sparse_14008, ___D_reached_heavy_13895_nnz_count_14001_local_19590, __bucket_13889_local_19897, __start_13872_local_19900, __delta_13871_local_19903, __remaining_13890_local_19906, __D_reached_heavy_13895_in_alt_14009, __active_13915_in_alt_14021, _init_arg_13909, _changed_13907, _D_prev_13916, _active_13917, __active_13917_nnz_count_14037, D_new, _D_new_nnz_count_14025, __changed_13907_local_19965, __D_new_nnz_count_14025_local_19968, _init_arg_14023, _D_new_alt_14022, _D_new_in_dense_14024, _init_arg_14035, __active_13917_alt_14034, __active_13917_in_dense_14036, __active_13917_size_14039, ___active_13917_alt_14034_size_14040, __active_13917_est_14041, __active_13917_use_dense_14038, ___active_13917_nnz_count_14037_local_20086, __active_13917_stored_14042, __active_13917_size_14043, __active_13917_to_sparse_14044, _D_new_size_14027, __D_new_alt_14022_size_14028, _D_new_est_14029, _D_new_use_dense_14026, __D_new_nnz_count_14025_local_20334, _D_new_stored_14030, _D_new_size_14031, _D_new_to_sparse_14032, __D_new_nnz_count_14025_local_20485, __changed_13907_local_20658, _D_new_in_alt_14033, __active_13917_in_alt_14045
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13899 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13900 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_13899_local_14061 = Finch.Scalar{true, Bool}(true)
    (_condition_13900, D, G, ) = kernel_f9830f2bcd8b4596aa3444097f355da1(D, source, G, _ok_13899, _condition_13900, __ok_13899_local_14061, finch_size(G, 0), finch_size(G, 1))
    __ok_13899_local_14061 = glam_release!(__ok_13899_local_14061, glam_args)
    _ok_13899 = glam_release!(_ok_13899, glam_args)
    if _condition_13900[]
        _condition_13900 = glam_release!(_condition_13900, glam_args)
        _delta_13871 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13872 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_13872_local_14076 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_13871, _start_13872, D, G, ) = kernel_6abae8eb1e6a40698f3eea5f29e617b6(D, G, _delta_13871, _start_13872, __start_13872_local_14076, finch_size(D, 0))
        __start_13872_local_14076 = glam_release!(__start_13872_local_14076, glam_args)
        _init_arg_13874 = glam_size(D, 0)
        _D_bucket_13873 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13874[]))), Int(_init_arg_13874[])))
        _ok_13881 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13898 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_13871_local_14101 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_13881_local_14104 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_13873, _condition_13898, _delta_13871, _init_arg_13874, _start_13872, D, G, ) = kernel_b932eb841cef470583fab617eafbcb66(G, _delta_13871, _D_bucket_13873, _init_arg_13874, _start_13872, D, _ok_13881, _condition_13898, __delta_13871_local_14101, __ok_13881_local_14104, finch_size(G, 0), finch_size(G, 1))
        __delta_13871_local_14101 = glam_release!(__delta_13871_local_14101, glam_args)
        __ok_13881_local_14104 = glam_release!(__ok_13881_local_14104, glam_args)
        _ok_13881 = glam_release!(_ok_13881, glam_args)
        if _condition_13898[]
            _condition_13898 = glam_release!(_condition_13898, glam_args)
            _D_reached_13886 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13874[]))), Int(_init_arg_13874[])))
            _init_arg_13874 = glam_release!(_init_arg_13874, glam_args)
            __D_reached_13886_nnz_count_13931 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __D_reached_13886_nnz_count_13931 = glam_release!(__D_reached_13886_nnz_count_13931, glam_args)
            _bucket_13882 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13883 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13888 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13873, _D_reached_13886, _bucket_13882, _condition_13888, _delta_13871, _start_13872, D, G, ) = kernel_f654049bc5b341f7ac38b4bb78c0c314(_D_bucket_13873, _D_reached_13886, _delta_13871, _start_13872, D, G, _bucket_13882, _remaining_13883, _condition_13888)
            _remaining_13883 = glam_release!(_remaining_13883, glam_args)
            _init_arg_13918 = glam_size(_D_bucket_13873, 0)
            _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
            _active_13911 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13918[]))), Int(_init_arg_13918[])))
            _init_arg_13918 = glam_release!(_init_arg_13918, glam_args)
            __active_13911_nnz_count_13943 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13911_nnz_count_13943 = glam_release!(__active_13911_nnz_count_13943, glam_args)
            _init_arg_13929 = glam_size(_D_reached_13886, 0)
            _D_reached_13886 = glam_release!(_D_reached_13886, glam_args)
            __D_reached_13886_alt_13928 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13929[]))), Int(_init_arg_13929[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13929[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13929 = glam_release!(_init_arg_13929, glam_args)
            _init_arg_13941 = glam_size(_active_13911, 0)
            __active_13911_alt_13940 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13941[]))), Int(_init_arg_13941[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13941[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13941 = glam_release!(_init_arg_13941, glam_args)
            while _condition_13888[]
                _condition_13888 = glam_release!(_condition_13888, glam_args)
                _lo_13884 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13885 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, _bucket_13882, _changed_13901, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_dce31b4688ff4b80879d9f7c7515938e(_start_13872, _bucket_13882, _delta_13871, __D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, D, G, _lo_13884, _hi_13885, _changed_13901)
                while _changed_13901[]
                    _changed_13901 = glam_release!(_changed_13901, glam_args)
                    _D_prev_13902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13886 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _changed_13901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_reached_13886_in_dense_13930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13911_in_dense_13942 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_reached_13886_nnz_count_13931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    __lo_13884_local_14239 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13885_local_14242 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13901_local_14245 = Finch.Scalar{false, Bool}(false)
                    ___D_reached_13886_nnz_count_13931_local_14248 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_reached_13886, _active_13911, _bucket_13882, _changed_13901, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_nnz_count_13931, ) = kernel_5b1c874bf508472cb80a249c65708e31(D, _lo_13884, _hi_13885, G, __D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, _bucket_13882, _delta_13871, _start_13872, _D_prev_13902, _D_bucket_13873, _D_reached_13886, _changed_13901, __D_reached_13886_in_dense_13930, __active_13911_in_dense_13942, __D_reached_13886_nnz_count_13931, __lo_13884_local_14239, __hi_13885_local_14242, __changed_13901_local_14245, ___D_reached_13886_nnz_count_13931_local_14248, finch_size(D, 0))
                    ___D_reached_13886_nnz_count_13931_local_14248 = glam_release!(___D_reached_13886_nnz_count_13931_local_14248, glam_args)
                    __D_reached_13886_nnz_count_13931 = glam_release!(__D_reached_13886_nnz_count_13931, glam_args)
                    __changed_13901_local_14245 = glam_release!(__changed_13901_local_14245, glam_args)
                    __hi_13885_local_14242 = glam_release!(__hi_13885_local_14242, glam_args)
                    __lo_13884_local_14239 = glam_release!(__lo_13884_local_14239, glam_args)
                    _D_prev_13902 = glam_release!(_D_prev_13902, glam_args)
                    while _changed_13901[]
                        _changed_13901 = glam_release!(_changed_13901, glam_args)
                        _D_prev_13902 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13884_local_14330 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13885_local_14333 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_e3a35058f36a4c6e988c94256ed054bf(D, _lo_13884, _hi_13885, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _start_13872, G, _D_prev_13902, _D_bucket_13873, __lo_13884_local_14330, __hi_13885_local_14333, finch_size(D, 0))
                        __D_reached_13886_in_dense_13930 = glam_release!(__D_reached_13886_in_dense_13930, glam_args)
                        __active_13911_in_dense_13942 = glam_release!(__active_13911_in_dense_13942, glam_args)
                        __hi_13885_local_14333 = glam_release!(__hi_13885_local_14333, glam_args)
                        __lo_13884_local_14330 = glam_release!(__lo_13884_local_14330, glam_args)
                        __active_13911_size_13945 = glam_size(_active_13911, 0)
                        ___active_13911_alt_13940_size_13946 = glam_size(__active_13911_alt_13940, 0)
                        __active_13911_est_13947 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_13911_use_dense_13944 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_c707f369e5f0475d8a947f1598d23fcf(___active_13911_alt_13940_size_13946, __active_13911_size_13945, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_est_13947, __active_13911_use_dense_13944)
                        ___active_13911_alt_13940_size_13946 = glam_release!(___active_13911_alt_13940_size_13946, glam_args)
                        __active_13911_est_13947 = glam_release!(__active_13911_est_13947, glam_args)
                        __active_13911_size_13945 = glam_release!(__active_13911_size_13945, glam_args)
                        if __active_13911_use_dense_13944[]
                            _active_13911 = glam_release!(_active_13911, glam_args)
                            _active_13911 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13873_prev_13910, 0), ))
                            __active_13911_nnz_count_13943 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13911_nnz_count_13943_local_14451 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_nnz_count_13943, ) = kernel_568ed07c544146d7be6fb59a08927880(__D_bucket_13873_prev_13910, _D_bucket_13873, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_prev_13902, _D_reached_13886, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, _active_13911, __active_13911_nnz_count_13943, ___active_13911_nnz_count_13943_local_14451, finch_size(__D_bucket_13873_prev_13910, 0))
                            ___active_13911_nnz_count_13943_local_14451 = glam_release!(___active_13911_nnz_count_13943_local_14451, glam_args)
                            __active_13911_use_dense_13944 = glam_release!(__active_13911_use_dense_13944, glam_args)
                            __active_13911_stored_13948 = glam_nnz(_active_13911, __active_13911_nnz_count_13943, 0)
                            __active_13911_nnz_count_13943 = glam_release!(__active_13911_nnz_count_13943, glam_args)
                            __active_13911_size_13949 = glam_size(_active_13911, 0)
                            __active_13911_use_dense_13944 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13911_to_sparse_13950 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_to_sparse_13950, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_8c3068e79ee544bf8a1ed4c1a9db439c(__active_13911_stored_13948, __active_13911_size_13949, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_use_dense_13944, __active_13911_to_sparse_13950)
                            __active_13911_size_13949 = glam_release!(__active_13911_size_13949, glam_args)
                            __active_13911_stored_13948 = glam_release!(__active_13911_stored_13948, glam_args)
                            if __active_13911_to_sparse_13950[]
                                __active_13911_to_sparse_13950 = glam_release!(__active_13911_to_sparse_13950, glam_args)
                                __active_13911_alt_13940 = glam_release!(__active_13911_alt_13940, glam_args)
                                __active_13911_alt_13940 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_13911, 0), ))
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_c20974c68dfe4cb7889c9f84c8a1ae74(_active_13911, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_alt_13940, finch_size(_active_13911, 0))
                            else
                                __active_13911_to_sparse_13950 = glam_release!(__active_13911_to_sparse_13950, glam_args)
                            end
                        else
                            __active_13911_alt_13940 = glam_release!(__active_13911_alt_13940, glam_args)
                            __active_13911_alt_13940 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13873_prev_13910, 0), ))
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_c1e3d58ec9984ca1b323631abd9560ed(__D_bucket_13873_prev_13910, _D_bucket_13873, __D_reached_13886_alt_13928, __active_13911_use_dense_13944, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_alt_13940, finch_size(__D_bucket_13873_prev_13910, 0))
                        end
                        __active_13911_in_dense_13942 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, __active_13911_use_dense_13944, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_1d0ca20499884ab28eb4ec5a0b2b711f(__active_13911_use_dense_13944, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __active_13911_in_dense_13942)
                        if __active_13911_use_dense_13944[]
                            __active_13911_use_dense_13944 = glam_release!(__active_13911_use_dense_13944, glam_args)
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_21d21c0747d5414a9515ebb44aa89d07(_active_13911, _D_bucket_13873, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, finch_size(_active_13911, 0))
                            __D_reached_13886_size_13933 = glam_size(_D_reached_13886, 0)
                            ___D_reached_13886_alt_13928_size_13934 = glam_size(__D_reached_13886_alt_13928, 0)
                            __D_reached_13886_est_13935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __D_reached_13886_use_dense_13932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_db3933a9126a482c939c16fb34fcb5de(___D_reached_13886_alt_13928_size_13934, __D_reached_13886_size_13933, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_est_13935, __D_reached_13886_use_dense_13932)
                            ___D_reached_13886_alt_13928_size_13934 = glam_release!(___D_reached_13886_alt_13928_size_13934, glam_args)
                            __D_reached_13886_est_13935 = glam_release!(__D_reached_13886_est_13935, glam_args)
                            __D_reached_13886_size_13933 = glam_release!(__D_reached_13886_size_13933, glam_args)
                            if __D_reached_13886_use_dense_13932[]
                                _D_reached_13886 = glam_release!(_D_reached_13886, glam_args)
                                _D_reached_13886 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                                __D_reached_13886_nnz_count_13931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___D_reached_13886_nnz_count_13931_local_14840 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_nnz_count_13931, ) = kernel_38550796fa5542f5886d2cb311dbe7f2(_active_13911, _D_bucket_13873, G, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, _D_reached_13886, __D_reached_13886_nnz_count_13931, ___D_reached_13886_nnz_count_13931_local_14840, finch_size(_active_13911, 0), finch_size(G, 1))
                                ___D_reached_13886_nnz_count_13931_local_14840 = glam_release!(___D_reached_13886_nnz_count_13931_local_14840, glam_args)
                                __D_reached_13886_use_dense_13932 = glam_release!(__D_reached_13886_use_dense_13932, glam_args)
                                _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                                __D_reached_13886_stored_13936 = glam_nnz(_D_reached_13886, __D_reached_13886_nnz_count_13931, 0)
                                __D_reached_13886_nnz_count_13931 = glam_release!(__D_reached_13886_nnz_count_13931, glam_args)
                                __D_reached_13886_size_13937 = glam_size(_D_reached_13886, 0)
                                __D_reached_13886_use_dense_13932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __D_reached_13886_to_sparse_13938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_to_sparse_13938, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_ddc40b2c781749d9b00da82423e59202(__D_reached_13886_stored_13936, __D_reached_13886_size_13937, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_use_dense_13932, __D_reached_13886_to_sparse_13938)
                                __D_reached_13886_size_13937 = glam_release!(__D_reached_13886_size_13937, glam_args)
                                __D_reached_13886_stored_13936 = glam_release!(__D_reached_13886_stored_13936, glam_args)
                                if __D_reached_13886_to_sparse_13938[]
                                    __D_reached_13886_to_sparse_13938 = glam_release!(__D_reached_13886_to_sparse_13938, glam_args)
                                    __D_reached_13886_alt_13928 = glam_release!(__D_reached_13886_alt_13928, glam_args)
                                    __D_reached_13886_alt_13928 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13886, 0), ))
                                    (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_2395c4e589bf49598487165d7586a128(_D_reached_13886, __D_bucket_13873_prev_13910, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_alt_13928, finch_size(_D_reached_13886, 0))
                                else
                                    __D_reached_13886_to_sparse_13938 = glam_release!(__D_reached_13886_to_sparse_13938, glam_args)
                                end
                            else
                                __D_reached_13886_alt_13928 = glam_release!(__D_reached_13886_alt_13928, glam_args)
                                __D_reached_13886_alt_13928 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_fec27f692f1245fd9780ef9853709ea1(_active_13911, _D_bucket_13873, G, __D_bucket_13873_prev_13910, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, __D_reached_13886_alt_13928, finch_size(_active_13911, 0), finch_size(G, 1))
                                _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                            end
                        else
                            __active_13911_use_dense_13944 = glam_release!(__active_13911_use_dense_13944, glam_args)
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_5bb1fbe663af44779d152a21cf430197(__active_13911_alt_13940, _D_bucket_13873, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, finch_size(__active_13911_alt_13940, 0))
                            __D_reached_13886_size_13933 = glam_size(_D_reached_13886, 0)
                            ___D_reached_13886_alt_13928_size_13934 = glam_size(__D_reached_13886_alt_13928, 0)
                            __D_reached_13886_est_13935 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __D_reached_13886_use_dense_13932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_db3933a9126a482c939c16fb34fcb5de(___D_reached_13886_alt_13928_size_13934, __D_reached_13886_size_13933, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_bucket_13873, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_est_13935, __D_reached_13886_use_dense_13932)
                            ___D_reached_13886_alt_13928_size_13934 = glam_release!(___D_reached_13886_alt_13928_size_13934, glam_args)
                            __D_reached_13886_est_13935 = glam_release!(__D_reached_13886_est_13935, glam_args)
                            __D_reached_13886_size_13933 = glam_release!(__D_reached_13886_size_13933, glam_args)
                            if __D_reached_13886_use_dense_13932[]
                                _D_reached_13886 = glam_release!(_D_reached_13886, glam_args)
                                _D_reached_13886 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                                __D_reached_13886_nnz_count_13931 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___D_reached_13886_nnz_count_13931_local_15065 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_nnz_count_13931, ) = kernel_69d3fe4ab5604256b920c75d6418fce3(__active_13911_alt_13940, _D_bucket_13873, G, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_in_dense_13942, _D_prev_13902, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, _D_reached_13886, __D_reached_13886_nnz_count_13931, ___D_reached_13886_nnz_count_13931_local_15065, finch_size(__active_13911_alt_13940, 0), finch_size(G, 1))
                                ___D_reached_13886_nnz_count_13931_local_15065 = glam_release!(___D_reached_13886_nnz_count_13931_local_15065, glam_args)
                                __D_reached_13886_use_dense_13932 = glam_release!(__D_reached_13886_use_dense_13932, glam_args)
                                _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                                __D_reached_13886_stored_13936 = glam_nnz(_D_reached_13886, __D_reached_13886_nnz_count_13931, 0)
                                __D_reached_13886_nnz_count_13931 = glam_release!(__D_reached_13886_nnz_count_13931, glam_args)
                                __D_reached_13886_size_13937 = glam_size(_D_reached_13886, 0)
                                __D_reached_13886_use_dense_13932 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __D_reached_13886_to_sparse_13938 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_to_sparse_13938, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_ddc40b2c781749d9b00da82423e59202(__D_reached_13886_stored_13936, __D_reached_13886_size_13937, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_use_dense_13932, __D_reached_13886_to_sparse_13938)
                                __D_reached_13886_size_13937 = glam_release!(__D_reached_13886_size_13937, glam_args)
                                __D_reached_13886_stored_13936 = glam_release!(__D_reached_13886_stored_13936, glam_args)
                                if __D_reached_13886_to_sparse_13938[]
                                    __D_reached_13886_to_sparse_13938 = glam_release!(__D_reached_13886_to_sparse_13938, glam_args)
                                    __D_reached_13886_alt_13928 = glam_release!(__D_reached_13886_alt_13928, glam_args)
                                    __D_reached_13886_alt_13928 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13886, 0), ))
                                    (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_2395c4e589bf49598487165d7586a128(_D_reached_13886, __D_bucket_13873_prev_13910, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_alt_13928, finch_size(_D_reached_13886, 0))
                                else
                                    __D_reached_13886_to_sparse_13938 = glam_release!(__D_reached_13886_to_sparse_13938, glam_args)
                                end
                            else
                                __D_reached_13886_alt_13928 = glam_release!(__D_reached_13886_alt_13928, glam_args)
                                __D_reached_13886_alt_13928 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                                (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_99ad3f8eafcd430693725901595ee3a4(__active_13911_alt_13940, _D_bucket_13873, G, __D_bucket_13873_prev_13910, __D_reached_13886_use_dense_13932, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, __D_reached_13886_alt_13928, finch_size(__active_13911_alt_13940, 0), finch_size(G, 1))
                                _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                            end
                        end
                        __D_reached_13886_in_dense_13930 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __D_reached_13886_use_dense_13932, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_869cfb4ca49246ce9823ae029f743606(__D_reached_13886_use_dense_13932, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, __D_reached_13886_in_dense_13930)
                        if __D_reached_13886_use_dense_13932[]
                            __D_reached_13886_use_dense_13932 = glam_release!(__D_reached_13886_use_dense_13932, glam_args)
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_83872acd30e140459531300e0610a82f(D, _D_reached_13886, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, G, finch_size(D, 0))
                        else
                            __D_reached_13886_use_dense_13932 = glam_release!(__D_reached_13886_use_dense_13932, glam_args)
                            (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_abbaa0e3ba354073aac0a3303f51fa8e(D, __D_reached_13886_alt_13928, __D_bucket_13873_prev_13910, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_prev_13902, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, G, finch_size(D, 0))
                        end
                        _changed_13901 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13901_local_15319 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_reached_13886, _active_13911, _bucket_13882, _changed_13901, _delta_13871, _hi_13885, _lo_13884, _start_13872, D, G, ) = kernel_a9c860da1f52491cbca141c51f456687(D, _D_prev_13902, __D_bucket_13873_prev_13910, __D_reached_13886_alt_13928, __D_reached_13886_in_dense_13930, __active_13911_alt_13940, __active_13911_in_dense_13942, _D_reached_13886, _active_13911, _bucket_13882, _delta_13871, _hi_13885, _lo_13884, _start_13872, G, _changed_13901, __changed_13901_local_15319, finch_size(D, 0))
                        __changed_13901_local_15319 = glam_release!(__changed_13901_local_15319, glam_args)
                        _D_prev_13902 = glam_release!(_D_prev_13902, glam_args)
                    end
                    _changed_13901 = glam_release!(_changed_13901, glam_args)
                    __D_reached_13886_in_alt_13939 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_reached_13886_alt_13928, __D_reached_13886_in_alt_13939, __active_13911_alt_13940, __active_13911_in_dense_13942, _active_13911, _bucket_13882, _delta_13871, _start_13872, D, G, ) = kernel_399f065b9c624587af7f8a53c287fdec(__D_reached_13886_in_dense_13930, __D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_dense_13942, _active_13911, _bucket_13882, _delta_13871, _start_13872, D, G, __D_reached_13886_in_alt_13939)
                    __D_bucket_13873_prev_13910 = glam_release!(__D_bucket_13873_prev_13910, glam_args)
                    __D_reached_13886_in_dense_13930 = glam_release!(__D_reached_13886_in_dense_13930, glam_args)
                    _D_reached_13886 = glam_release!(_D_reached_13886, glam_args)
                    _hi_13885 = glam_release!(_hi_13885, glam_args)
                    _lo_13884 = glam_release!(_lo_13884, glam_args)
                    if __D_reached_13886_in_alt_13939[]
                        __D_reached_13886_in_alt_13939 = glam_release!(__D_reached_13886_in_alt_13939, glam_args)
                    else
                        __D_reached_13886_in_alt_13939 = glam_release!(__D_reached_13886_in_alt_13939, glam_args)
                    end
                    __active_13911_in_alt_13951 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_reached_13886_alt_13928, __active_13911_alt_13940, __active_13911_in_alt_13951, _active_13911, _bucket_13882, _delta_13871, _start_13872, D, G, ) = kernel_9385222197b84940a26b47b7d5297a92(__active_13911_in_dense_13942, __D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, _bucket_13882, _delta_13871, _start_13872, D, G, __active_13911_in_alt_13951)
                    __active_13911_in_dense_13942 = glam_release!(__active_13911_in_dense_13942, glam_args)
                    if __active_13911_in_alt_13951[]
                        __active_13911_in_alt_13951 = glam_release!(__active_13911_in_alt_13951, glam_args)
                        _active_13911 = glam_release!(_active_13911, glam_args)
                        _active_13911 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_13911_alt_13940, 0), ))
                        __active_13911_nnz_count_13943 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13911_nnz_count_13943_local_15373 = Finch.Scalar{0, Int64}(0)
                        (__D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, _bucket_13882, _delta_13871, _start_13872, D, G, __active_13911_nnz_count_13943, ) = kernel_aa4f2a28f7e7454a8604f78d7b8f562c(__active_13911_alt_13940, __D_reached_13886_alt_13928, _bucket_13882, _delta_13871, _start_13872, D, G, _active_13911, __active_13911_nnz_count_13943, ___active_13911_nnz_count_13943_local_15373, finch_size(__active_13911_alt_13940, 0))
                        ___active_13911_nnz_count_13943_local_15373 = glam_release!(___active_13911_nnz_count_13943_local_15373, glam_args)
                        __active_13911_nnz_count_13943 = glam_release!(__active_13911_nnz_count_13943, glam_args)
                    else
                        __active_13911_in_alt_13951 = glam_release!(__active_13911_in_alt_13951, glam_args)
                    end
                    break
                end
                _changed_13901 = glam_release!(_changed_13901, glam_args)
                _remaining_13883 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13888 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13882_local_14278 = Finch.Scalar{0, Int64}(0)
                __start_13872_local_14281 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13871_local_14284 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13883_local_14287 = Finch.Scalar{0, Int64}(0)
                (__D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, _bucket_13882, _condition_13888, _delta_13871, _start_13872, D, G, ) = kernel_ac8a9367e66f4df9a07a20fb40ae459a(_bucket_13882, D, _start_13872, _delta_13871, __D_reached_13886_alt_13928, __active_13911_alt_13940, _active_13911, G, _remaining_13883, _condition_13888, __bucket_13882_local_14278, __start_13872_local_14281, __delta_13871_local_14284, __remaining_13883_local_14287, finch_size(D, 0))
                __bucket_13882_local_14278 = glam_release!(__bucket_13882_local_14278, glam_args)
                __delta_13871_local_14284 = glam_release!(__delta_13871_local_14284, glam_args)
                __remaining_13883_local_14287 = glam_release!(__remaining_13883_local_14287, glam_args)
                __start_13872_local_14281 = glam_release!(__start_13872_local_14281, glam_args)
                _hi_13885 = glam_release!(_hi_13885, glam_args)
                _lo_13884 = glam_release!(_lo_13884, glam_args)
                _remaining_13883 = glam_release!(_remaining_13883, glam_args)
            end
            _condition_13888 = glam_release!(_condition_13888, glam_args)
            __D_reached_13886_alt_13928 = glam_release!(__D_reached_13886_alt_13928, glam_args)
            __active_13911_alt_13940 = glam_release!(__active_13911_alt_13940, glam_args)
            _active_13911 = glam_release!(_active_13911, glam_args)
            _bucket_13882 = glam_release!(_bucket_13882, glam_args)
            _delta_13871 = glam_release!(_delta_13871, glam_args)
            _start_13872 = glam_release!(_start_13872, glam_args)
        else
            _condition_13898 = glam_release!(_condition_13898, glam_args)
            _G_L_13875 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13878 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            __delta_13871_local_14135 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_13873, _G_H_13878, _G_L_13875, _delta_13871, _init_arg_13874, _start_13872, D, ) = kernel_70190b7dc47c4cadb91b2b147a7257fd(_delta_13871, G, _D_bucket_13873, _init_arg_13874, _start_13872, D, _G_L_13875, _G_H_13878, __delta_13871_local_14135, finch_size(G, 0), finch_size(G, 1))
            __delta_13871_local_14135 = glam_release!(__delta_13871_local_14135, glam_args)
            _D_reached_13893 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13874[]))), Int(_init_arg_13874[])))
            _init_arg_13874 = glam_release!(_init_arg_13874, glam_args)
            __D_reached_13893_nnz_count_13955 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
            _bucket_13889 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13890 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13897 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, ) = kernel_71b32af4de5d45f882e2d7f2fb395e37(_D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _delta_13871, _start_13872, D, _bucket_13889, _remaining_13890, _condition_13897)
            _remaining_13890 = glam_release!(_remaining_13890, glam_args)
            while _condition_13897[]
                _condition_13897 = glam_release!(_condition_13897, glam_args)
                _lo_13891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_e826d3b0a43645749469df2ee92a0a53(_start_13872, _bucket_13889, _delta_13871, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, D, _lo_13891, _hi_13892, _changed_13904)
                while _changed_13904[]
                    _changed_13904 = glam_release!(_changed_13904, glam_args)
                    _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                    _D_prev_13905 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __lo_13891_local_15461 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13892_local_15464 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_9d73b6f4d6044039a042d07baa4e79f4(D, _lo_13891, _hi_13892, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, _D_prev_13905, _D_bucket_13873, __lo_13891_local_15461, __hi_13892_local_15464, finch_size(D, 0))
                    __hi_13892_local_15464 = glam_release!(__hi_13892_local_15464, glam_args)
                    __lo_13891_local_15461 = glam_release!(__lo_13891_local_15461, glam_args)
                    _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                    _init_arg_13922 = glam_size(_D_bucket_13873, 0)
                    __D_bucket_13873_prev_13912 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13873, 0), ))
                    (__D_bucket_13873_prev_13912, _D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _init_arg_13922, _lo_13891, _start_13872, D, ) = kernel_c1b5e24cd3564dc9b4adf1be3b9540d6(_D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _init_arg_13922, _lo_13891, _start_13872, D, __D_bucket_13873_prev_13912, finch_size(_D_bucket_13873, 0))
                    _active_13913 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13922[]))), Int(_init_arg_13922[])))
                    _init_arg_13922 = glam_release!(_init_arg_13922, glam_args)
                    __active_13913_nnz_count_13967 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_13913_nnz_count_13967 = glam_release!(__active_13913_nnz_count_13967, glam_args)
                    _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13875, 1), ))
                    _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    __changed_13904_local_15545 = Finch.Scalar{false, Bool}(false)
                    ___D_reached_13893_nnz_count_13955_local_15548 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13873_prev_13912, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_e6983bc8c2ec4d30aaeda54d826a25fb(_D_bucket_13873, _G_L_13875, D, _D_prev_13905, __D_bucket_13873_prev_13912, _G_H_13878, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, _D_reached_13893, _changed_13904, __D_reached_13893_nnz_count_13955, __changed_13904_local_15545, ___D_reached_13893_nnz_count_13955_local_15548, finch_size(_D_bucket_13873, 0), finch_size(_G_L_13875, 1))
                    ___D_reached_13893_nnz_count_13955_local_15548 = glam_release!(___D_reached_13893_nnz_count_13955_local_15548, glam_args)
                    __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                    __changed_13904_local_15545 = glam_release!(__changed_13904_local_15545, glam_args)
                    _D_prev_13905 = glam_release!(_D_prev_13905, glam_args)
                    _init_arg_13953 = glam_size(_D_reached_13893, 0)
                    __D_reached_13893_alt_13952 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13953[]))), Int(_init_arg_13953[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13953[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13953 = glam_release!(_init_arg_13953, glam_args)
                    __D_reached_13893_in_dense_13954 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_8617a1d9cca5405baa3f10c513f59d9e(__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_in_dense_13954)
                    _init_arg_13965 = glam_size(_active_13913, 0)
                    __active_13913_alt_13964 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13965[]))), Int(_init_arg_13965[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13965[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13965 = glam_release!(_init_arg_13965, glam_args)
                    __active_13913_in_dense_13966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_835800f1d3cf4d14b9acec8cbdc48ee3(__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_in_dense_13966)
                    while _changed_13904[]
                        _changed_13904 = glam_release!(_changed_13904, glam_args)
                        _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                        _D_prev_13905 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13891_local_15680 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13892_local_15683 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_7e3725f2c1fc4a96b1055fc8f12dd13d(D, _lo_13891, _hi_13892, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, _D_prev_13905, _D_bucket_13873, __lo_13891_local_15680, __hi_13892_local_15683, finch_size(D, 0))
                        __D_reached_13893_in_dense_13954 = glam_release!(__D_reached_13893_in_dense_13954, glam_args)
                        __active_13913_in_dense_13966 = glam_release!(__active_13913_in_dense_13966, glam_args)
                        __hi_13892_local_15683 = glam_release!(__hi_13892_local_15683, glam_args)
                        __lo_13891_local_15680 = glam_release!(__lo_13891_local_15680, glam_args)
                        __active_13913_size_13969 = glam_size(_active_13913, 0)
                        ___active_13913_alt_13964_size_13970 = glam_size(__active_13913_alt_13964, 0)
                        __active_13913_est_13971 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_13913_use_dense_13968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_59956c80c85f42e2b4bcb2cbac96d850(___active_13913_alt_13964_size_13970, __active_13913_size_13969, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_est_13971, __active_13913_use_dense_13968)
                        ___active_13913_alt_13964_size_13970 = glam_release!(___active_13913_alt_13964_size_13970, glam_args)
                        __active_13913_est_13971 = glam_release!(__active_13913_est_13971, glam_args)
                        __active_13913_size_13969 = glam_release!(__active_13913_size_13969, glam_args)
                        if __active_13913_use_dense_13968[]
                            _active_13913 = glam_release!(_active_13913, glam_args)
                            _active_13913 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13873_prev_13912, 0), ))
                            __active_13913_nnz_count_13967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13913_nnz_count_13967_local_15813 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_nnz_count_13967, ) = kernel_de77ef66eb0a4ba8829a9753d3318930(__D_bucket_13873_prev_13912, _D_bucket_13873, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _active_13913, __active_13913_nnz_count_13967, ___active_13913_nnz_count_13967_local_15813, finch_size(__D_bucket_13873_prev_13912, 0))
                            ___active_13913_nnz_count_13967_local_15813 = glam_release!(___active_13913_nnz_count_13967_local_15813, glam_args)
                            __active_13913_use_dense_13968 = glam_release!(__active_13913_use_dense_13968, glam_args)
                            __active_13913_stored_13972 = glam_nnz(_active_13913, __active_13913_nnz_count_13967, 0)
                            __active_13913_nnz_count_13967 = glam_release!(__active_13913_nnz_count_13967, glam_args)
                            __active_13913_size_13973 = glam_size(_active_13913, 0)
                            __active_13913_use_dense_13968 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13913_to_sparse_13974 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_to_sparse_13974, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_79cf5930bc2c42bdb0dea6efbffac47a(__active_13913_stored_13972, __active_13913_size_13973, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_use_dense_13968, __active_13913_to_sparse_13974)
                            __active_13913_size_13973 = glam_release!(__active_13913_size_13973, glam_args)
                            __active_13913_stored_13972 = glam_release!(__active_13913_stored_13972, glam_args)
                            if __active_13913_to_sparse_13974[]
                                __active_13913_to_sparse_13974 = glam_release!(__active_13913_to_sparse_13974, glam_args)
                                __active_13913_alt_13964 = glam_release!(__active_13913_alt_13964, glam_args)
                                __active_13913_alt_13964 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_13913, 0), ))
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_7f6d9c199c014bfca2a69844000c4b47(_active_13913, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_alt_13964, finch_size(_active_13913, 0))
                            else
                                __active_13913_to_sparse_13974 = glam_release!(__active_13913_to_sparse_13974, glam_args)
                            end
                        else
                            __active_13913_alt_13964 = glam_release!(__active_13913_alt_13964, glam_args)
                            __active_13913_alt_13964 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13873_prev_13912, 0), ))
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_c229fad2322d4c6490d279b7dd5ceb16(__D_bucket_13873_prev_13912, _D_bucket_13873, __D_reached_13893_alt_13952, __active_13913_use_dense_13968, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_alt_13964, finch_size(__D_bucket_13873_prev_13912, 0))
                        end
                        __active_13913_in_dense_13966 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, __active_13913_use_dense_13968, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_f25e7733133946968ab4870be05ec223(__active_13913_use_dense_13968, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_in_dense_13966)
                        if __active_13913_use_dense_13968[]
                            __active_13913_use_dense_13968 = glam_release!(__active_13913_use_dense_13968, glam_args)
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_e2972e30eccf4617ad274d728e389692(_active_13913, _D_bucket_13873, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, finch_size(_active_13913, 0))
                            __D_reached_13893_size_13957 = glam_size(_D_reached_13893, 0)
                            ___D_reached_13893_alt_13952_size_13958 = glam_size(__D_reached_13893_alt_13952, 0)
                            __D_reached_13893_est_13959 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __D_reached_13893_use_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_8f4b25e68bee42588a60b813357466fc(___D_reached_13893_alt_13952_size_13958, __D_reached_13893_size_13957, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_est_13959, __D_reached_13893_use_dense_13956)
                            ___D_reached_13893_alt_13952_size_13958 = glam_release!(___D_reached_13893_alt_13952_size_13958, glam_args)
                            __D_reached_13893_est_13959 = glam_release!(__D_reached_13893_est_13959, glam_args)
                            __D_reached_13893_size_13957 = glam_release!(__D_reached_13893_size_13957, glam_args)
                            if __D_reached_13893_use_dense_13956[]
                                _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                                _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13875, 1), ))
                                __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___D_reached_13893_nnz_count_13955_local_16241 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_95b9a00f4a03426ab8708ab13c4cb71d(_active_13913, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_prev_13905, _G_H_13878, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _D_reached_13893, __D_reached_13893_nnz_count_13955, ___D_reached_13893_nnz_count_13955_local_16241, finch_size(_active_13913, 0), finch_size(_G_L_13875, 1))
                                ___D_reached_13893_nnz_count_13955_local_16241 = glam_release!(___D_reached_13893_nnz_count_13955_local_16241, glam_args)
                                __D_reached_13893_use_dense_13956 = glam_release!(__D_reached_13893_use_dense_13956, glam_args)
                                __D_reached_13893_stored_13960 = glam_nnz(_D_reached_13893, __D_reached_13893_nnz_count_13955, 0)
                                __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                                __D_reached_13893_size_13961 = glam_size(_D_reached_13893, 0)
                                __D_reached_13893_use_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __D_reached_13893_to_sparse_13962 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_to_sparse_13962, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fd033f53ddca422b90a76c4d22a73a03(__D_reached_13893_stored_13960, __D_reached_13893_size_13961, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_use_dense_13956, __D_reached_13893_to_sparse_13962)
                                __D_reached_13893_size_13961 = glam_release!(__D_reached_13893_size_13961, glam_args)
                                __D_reached_13893_stored_13960 = glam_release!(__D_reached_13893_stored_13960, glam_args)
                                if __D_reached_13893_to_sparse_13962[]
                                    __D_reached_13893_to_sparse_13962 = glam_release!(__D_reached_13893_to_sparse_13962, glam_args)
                                    __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                                    __D_reached_13893_alt_13952 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13893, 0), ))
                                    (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_76540fbaee89402d846d57f5df78a5a6(_D_reached_13893, __D_bucket_13873_prev_13912, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13952, finch_size(_D_reached_13893, 0))
                                else
                                    __D_reached_13893_to_sparse_13962 = glam_release!(__D_reached_13893_to_sparse_13962, glam_args)
                                end
                            else
                                __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                                __D_reached_13893_alt_13952 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_13875, 1), ))
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_2f68270cf4f4438589dc1fe341e5c36e(_active_13913, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_prev_13905, _D_reached_13893, _G_H_13878, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13952, finch_size(_active_13913, 0), finch_size(_G_L_13875, 1))
                            end
                        else
                            __active_13913_use_dense_13968 = glam_release!(__active_13913_use_dense_13968, glam_args)
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_7b1463195d4e404fb723a875da3cc561(__active_13913_alt_13964, _D_bucket_13873, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_in_dense_13966, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, finch_size(__active_13913_alt_13964, 0))
                            __D_reached_13893_size_13957 = glam_size(_D_reached_13893, 0)
                            ___D_reached_13893_alt_13952_size_13958 = glam_size(__D_reached_13893_alt_13952, 0)
                            __D_reached_13893_est_13959 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __D_reached_13893_use_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_8f4b25e68bee42588a60b813357466fc(___D_reached_13893_alt_13952_size_13958, __D_reached_13893_size_13957, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_est_13959, __D_reached_13893_use_dense_13956)
                            ___D_reached_13893_alt_13952_size_13958 = glam_release!(___D_reached_13893_alt_13952_size_13958, glam_args)
                            __D_reached_13893_est_13959 = glam_release!(__D_reached_13893_est_13959, glam_args)
                            __D_reached_13893_size_13957 = glam_release!(__D_reached_13893_size_13957, glam_args)
                            if __D_reached_13893_use_dense_13956[]
                                _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                                _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13875, 1), ))
                                __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___D_reached_13893_nnz_count_13955_local_16492 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_c974aced01484c068db6cfcaceb9e83e(__active_13913_alt_13964, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_in_dense_13966, _D_prev_13905, _G_H_13878, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _D_reached_13893, __D_reached_13893_nnz_count_13955, ___D_reached_13893_nnz_count_13955_local_16492, finch_size(__active_13913_alt_13964, 0), finch_size(_G_L_13875, 1))
                                ___D_reached_13893_nnz_count_13955_local_16492 = glam_release!(___D_reached_13893_nnz_count_13955_local_16492, glam_args)
                                __D_reached_13893_use_dense_13956 = glam_release!(__D_reached_13893_use_dense_13956, glam_args)
                                __D_reached_13893_stored_13960 = glam_nnz(_D_reached_13893, __D_reached_13893_nnz_count_13955, 0)
                                __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                                __D_reached_13893_size_13961 = glam_size(_D_reached_13893, 0)
                                __D_reached_13893_use_dense_13956 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __D_reached_13893_to_sparse_13962 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_to_sparse_13962, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fd033f53ddca422b90a76c4d22a73a03(__D_reached_13893_stored_13960, __D_reached_13893_size_13961, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_use_dense_13956, __D_reached_13893_to_sparse_13962)
                                __D_reached_13893_size_13961 = glam_release!(__D_reached_13893_size_13961, glam_args)
                                __D_reached_13893_stored_13960 = glam_release!(__D_reached_13893_stored_13960, glam_args)
                                if __D_reached_13893_to_sparse_13962[]
                                    __D_reached_13893_to_sparse_13962 = glam_release!(__D_reached_13893_to_sparse_13962, glam_args)
                                    __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                                    __D_reached_13893_alt_13952 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13893, 0), ))
                                    (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_76540fbaee89402d846d57f5df78a5a6(_D_reached_13893, __D_bucket_13873_prev_13912, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13952, finch_size(_D_reached_13893, 0))
                                else
                                    __D_reached_13893_to_sparse_13962 = glam_release!(__D_reached_13893_to_sparse_13962, glam_args)
                                end
                            else
                                __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                                __D_reached_13893_alt_13952 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_13875, 1), ))
                                (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_0e997cbb6c5e4a52aaede2e379a4d1be(__active_13913_alt_13964, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_reached_13893_use_dense_13956, __active_13913_in_dense_13966, _D_prev_13905, _D_reached_13893, _G_H_13878, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13952, finch_size(__active_13913_alt_13964, 0), finch_size(_G_L_13875, 1))
                            end
                        end
                        __D_reached_13893_in_dense_13954 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __D_reached_13893_use_dense_13956, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_3fb23394097a4d638ea2b77d85ce0d3b(__D_reached_13893_use_dense_13956, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_in_dense_13954)
                        if __D_reached_13893_use_dense_13956[]
                            __D_reached_13893_use_dense_13956 = glam_release!(__D_reached_13893_use_dense_13956, glam_args)
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_7636d3ea36a74aeeae20de495472a494(D, _D_reached_13893, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, finch_size(D, 0))
                        else
                            __D_reached_13893_use_dense_13956 = glam_release!(__D_reached_13893_use_dense_13956, glam_args)
                            (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_1016bfb67a0341bc8f471cb39ceff6e7(D, __D_reached_13893_alt_13952, __D_bucket_13873_prev_13912, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, finch_size(D, 0))
                        end
                        _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13904_local_16785 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_89ff8a41513d4cccbc26b20130e0c6a4(D, _D_prev_13905, __D_bucket_13873_prev_13912, __D_reached_13893_alt_13952, __D_reached_13893_in_dense_13954, __active_13913_alt_13964, __active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, _changed_13904, __changed_13904_local_16785, finch_size(D, 0))
                        __changed_13904_local_16785 = glam_release!(__changed_13904_local_16785, glam_args)
                        _D_prev_13905 = glam_release!(_D_prev_13905, glam_args)
                    end
                    _changed_13904 = glam_release!(_changed_13904, glam_args)
                    __D_reached_13893_in_alt_13963 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_reached_13893_alt_13952, __D_reached_13893_in_alt_13963, __active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_ca896e3639a148bdae6fd3e1965e6a92(__D_reached_13893_in_dense_13954, __D_reached_13893_alt_13952, __active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_13893_in_alt_13963)
                    __D_bucket_13873_prev_13912 = glam_release!(__D_bucket_13873_prev_13912, glam_args)
                    __D_reached_13893_in_dense_13954 = glam_release!(__D_reached_13893_in_dense_13954, glam_args)
                    __active_13913_alt_13964 = glam_release!(__active_13913_alt_13964, glam_args)
                    _active_13913 = glam_release!(_active_13913, glam_args)
                    _hi_13892 = glam_release!(_hi_13892, glam_args)
                    _lo_13891 = glam_release!(_lo_13891, glam_args)
                    if __D_reached_13893_in_alt_13963[]
                        __D_reached_13893_in_alt_13963 = glam_release!(__D_reached_13893_in_alt_13963, glam_args)
                        _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                        _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13893_alt_13952, 0), ))
                        __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_13893_nnz_count_13955_local_16819 = Finch.Scalar{0, Int64}(0)
                        (__active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_43b9aba51c2049638d7ebcb57e156886(__D_reached_13893_alt_13952, __active_13913_in_dense_13966, _D_bucket_13873, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, _D_reached_13893, __D_reached_13893_nnz_count_13955, ___D_reached_13893_nnz_count_13955_local_16819, finch_size(__D_reached_13893_alt_13952, 0))
                        ___D_reached_13893_nnz_count_13955_local_16819 = glam_release!(___D_reached_13893_nnz_count_13955_local_16819, glam_args)
                        __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                        __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                    else
                        __D_reached_13893_in_alt_13963 = glam_release!(__D_reached_13893_in_alt_13963, glam_args)
                        __D_reached_13893_alt_13952 = glam_release!(__D_reached_13893_alt_13952, glam_args)
                    end
                    __active_13913_in_alt_13975 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13913_in_alt_13975, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_7951d5de62dc42bb94782f005a97f4a5(__active_13913_in_dense_13966, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _start_13872, D, __active_13913_in_alt_13975)
                    __active_13913_in_dense_13966 = glam_release!(__active_13913_in_dense_13966, glam_args)
                    if __active_13913_in_alt_13975[]
                        __active_13913_in_alt_13975 = glam_release!(__active_13913_in_alt_13975, glam_args)
                    else
                        __active_13913_in_alt_13975 = glam_release!(__active_13913_in_alt_13975, glam_args)
                    end
                    break
                end
                _changed_13904 = glam_release!(_changed_13904, glam_args)
                _init_arg_13924 = glam_size(_D_bucket_13873, 0)
                _hi_13892 = glam_release!(_hi_13892, glam_args)
                _lo_13891 = glam_release!(_lo_13891, glam_args)
                __D_bucket_13873_prev_13914 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13873, 0), ))
                (__D_bucket_13873_prev_13914, _D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _init_arg_13924, _start_13872, D, ) = kernel_7f2b001aa6194293a22964226547fdf1(_D_bucket_13873, _D_reached_13893, _G_H_13878, _G_L_13875, _bucket_13889, _delta_13871, _init_arg_13924, _start_13872, D, __D_bucket_13873_prev_13914, finch_size(_D_bucket_13873, 0))
                _active_13915 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13924[]))), Int(_init_arg_13924[])))
                __active_13915_nnz_count_14013 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13915_nnz_count_14013 = glam_release!(__active_13915_nnz_count_14013, glam_args)
                _D_reached_heavy_13895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_13878, 1), ))
                _remaining_13890 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13897 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __D_reached_heavy_13895_nnz_count_14001 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __bucket_13889_local_16923 = Finch.Scalar{0, Int64}(0)
                __start_13872_local_16926 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13871_local_16929 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13890_local_16932 = Finch.Scalar{0, Int64}(0)
                ___D_reached_heavy_13895_nnz_count_14001_local_16935 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_13873_prev_13914, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _init_arg_13924, _start_13872, D, __D_reached_heavy_13895_nnz_count_14001, ) = kernel_0c6a90ea42e84d059b6a5e6dd4ad74a4(_D_bucket_13873, _G_H_13878, D, _bucket_13889, _start_13872, _delta_13871, __D_bucket_13873_prev_13914, _D_reached_13893, _G_L_13875, _active_13915, _init_arg_13924, _D_reached_heavy_13895, _remaining_13890, _condition_13897, __D_reached_heavy_13895_nnz_count_14001, __bucket_13889_local_16923, __start_13872_local_16926, __delta_13871_local_16929, __remaining_13890_local_16932, ___D_reached_heavy_13895_nnz_count_14001_local_16935, finch_size(_D_bucket_13873, 0), finch_size(_G_H_13878, 1))
                ___D_reached_heavy_13895_nnz_count_14001_local_16935 = glam_release!(___D_reached_heavy_13895_nnz_count_14001_local_16935, glam_args)
                __D_reached_heavy_13895_nnz_count_14001 = glam_release!(__D_reached_heavy_13895_nnz_count_14001, glam_args)
                __bucket_13889_local_16923 = glam_release!(__bucket_13889_local_16923, glam_args)
                __delta_13871_local_16929 = glam_release!(__delta_13871_local_16929, glam_args)
                __remaining_13890_local_16932 = glam_release!(__remaining_13890_local_16932, glam_args)
                __start_13872_local_16926 = glam_release!(__start_13872_local_16926, glam_args)
                _remaining_13890 = glam_release!(_remaining_13890, glam_args)
                _active_13913 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13924[]))), Int(_init_arg_13924[])))
                _init_arg_13924 = glam_release!(_init_arg_13924, glam_args)
                __active_13913_nnz_count_13967 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13913_nnz_count_13967 = glam_release!(__active_13913_nnz_count_13967, glam_args)
                _init_arg_13999 = glam_size(_D_reached_heavy_13895, 0)
                __D_reached_heavy_13895_alt_13998 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13999[]))), Int(_init_arg_13999[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13999[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13999 = glam_release!(_init_arg_13999, glam_args)
                __D_reached_heavy_13895_in_dense_14000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_13873_prev_13914, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, ) = kernel_011337ef51c54f19ba3d448f705f004f(__D_bucket_13873_prev_13914, __D_reached_heavy_13895_alt_13998, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, __D_reached_heavy_13895_in_dense_14000)
                _init_arg_14011 = glam_size(_active_13915, 0)
                __active_13915_alt_14010 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_14011[]))), Int(_init_arg_14011[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14011[])), Finch.PlusOneVector(Int64[])))
                _init_arg_14011 = glam_release!(_init_arg_14011, glam_args)
                __active_13915_in_dense_14012 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_13873_prev_13914, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, ) = kernel_ea0c6f7dff7d4454a0fcb1e7d6b36581(__D_bucket_13873_prev_13914, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13915_alt_14010, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, __active_13915_in_dense_14012)
                _init_arg_13977 = glam_size(_D_reached_13893, 0)
                _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                __D_reached_13893_alt_13976 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13977[]))), Int(_init_arg_13977[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13977[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13977 = glam_release!(_init_arg_13977, glam_args)
                _init_arg_13988 = glam_size(_active_13913, 0)
                __active_13913_alt_13987 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13988[]))), Int(_init_arg_13988[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13988[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13988 = glam_release!(_init_arg_13988, glam_args)
                while _condition_13897[]
                    _condition_13897 = glam_release!(_condition_13897, glam_args)
                    _lo_13891 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_13892 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_5e9dd9c30c794a8182cf8520469b3a80(_start_13872, _bucket_13889, _delta_13871, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, D, _lo_13891, _hi_13892, _changed_13904)
                    __D_reached_heavy_13895_in_dense_14000 = glam_release!(__D_reached_heavy_13895_in_dense_14000, glam_args)
                    __active_13915_in_dense_14012 = glam_release!(__active_13915_in_dense_14012, glam_args)
                    while _changed_13904[]
                        _changed_13904 = glam_release!(_changed_13904, glam_args)
                        _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                        _D_prev_13905 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_13873_prev_13912 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __D_reached_13893_in_dense_13978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13913_in_dense_13989 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __lo_13891_local_17159 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13892_local_17162 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13904_local_17165 = Finch.Scalar{false, Bool}(false)
                        ___D_reached_13893_nnz_count_13955_local_17168 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_8d6ab087e0b340049344a0b56d589621(D, _lo_13891, _hi_13892, _G_L_13875, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_reached_heavy_13895, _G_H_13878, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, _D_prev_13905, _D_bucket_13873, __D_bucket_13873_prev_13912, _D_reached_13893, _changed_13904, __D_reached_13893_in_dense_13978, __active_13913_in_dense_13989, __D_reached_13893_nnz_count_13955, __lo_13891_local_17159, __hi_13892_local_17162, __changed_13904_local_17165, ___D_reached_13893_nnz_count_13955_local_17168, finch_size(D, 0))
                        ___D_reached_13893_nnz_count_13955_local_17168 = glam_release!(___D_reached_13893_nnz_count_13955_local_17168, glam_args)
                        __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                        __changed_13904_local_17165 = glam_release!(__changed_13904_local_17165, glam_args)
                        __hi_13892_local_17162 = glam_release!(__hi_13892_local_17162, glam_args)
                        __lo_13891_local_17159 = glam_release!(__lo_13891_local_17159, glam_args)
                        _D_prev_13905 = glam_release!(_D_prev_13905, glam_args)
                        while _changed_13904[]
                            _changed_13904 = glam_release!(_changed_13904, glam_args)
                            _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                            _D_prev_13905 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_13873 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            __lo_13891_local_17230 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_13892_local_17233 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_538f32d6cc2d49b8aee72d6cd7af7d48(D, _lo_13891, _hi_13892, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, _D_prev_13905, _D_bucket_13873, __lo_13891_local_17230, __hi_13892_local_17233, finch_size(D, 0))
                            __D_reached_13893_in_dense_13978 = glam_release!(__D_reached_13893_in_dense_13978, glam_args)
                            __active_13913_in_dense_13989 = glam_release!(__active_13913_in_dense_13989, glam_args)
                            __hi_13892_local_17233 = glam_release!(__hi_13892_local_17233, glam_args)
                            __lo_13891_local_17230 = glam_release!(__lo_13891_local_17230, glam_args)
                            __active_13913_size_13991 = glam_size(_active_13913, 0)
                            ___active_13913_alt_13987_size_13992 = glam_size(__active_13913_alt_13987, 0)
                            __active_13913_est_13993 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __active_13913_use_dense_13990 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_792b28886172430ba3d45b5cc17fe9d3(___active_13913_alt_13987_size_13992, __active_13913_size_13991, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_est_13993, __active_13913_use_dense_13990)
                            ___active_13913_alt_13987_size_13992 = glam_release!(___active_13913_alt_13987_size_13992, glam_args)
                            __active_13913_est_13993 = glam_release!(__active_13913_est_13993, glam_args)
                            __active_13913_size_13991 = glam_release!(__active_13913_size_13991, glam_args)
                            if __active_13913_use_dense_13990[]
                                _active_13913 = glam_release!(_active_13913, glam_args)
                                _active_13913 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13873_prev_13912, 0), ))
                                __active_13913_nnz_count_13967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___active_13913_nnz_count_13967_local_17411 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_nnz_count_13967, ) = kernel_a4f62fbad2964b4f8d906c03a0db7150(__D_bucket_13873_prev_13912, _D_bucket_13873, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _active_13913, __active_13913_nnz_count_13967, ___active_13913_nnz_count_13967_local_17411, finch_size(__D_bucket_13873_prev_13912, 0))
                                ___active_13913_nnz_count_13967_local_17411 = glam_release!(___active_13913_nnz_count_13967_local_17411, glam_args)
                                __active_13913_use_dense_13990 = glam_release!(__active_13913_use_dense_13990, glam_args)
                                __active_13913_stored_13994 = glam_nnz(_active_13913, __active_13913_nnz_count_13967, 0)
                                __active_13913_nnz_count_13967 = glam_release!(__active_13913_nnz_count_13967, glam_args)
                                __active_13913_size_13995 = glam_size(_active_13913, 0)
                                __active_13913_use_dense_13990 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_13913_to_sparse_13996 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_to_sparse_13996, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_dcf63bfa37a2491485a12c9628e551f8(__active_13913_stored_13994, __active_13913_size_13995, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_use_dense_13990, __active_13913_to_sparse_13996)
                                __active_13913_size_13995 = glam_release!(__active_13913_size_13995, glam_args)
                                __active_13913_stored_13994 = glam_release!(__active_13913_stored_13994, glam_args)
                                if __active_13913_to_sparse_13996[]
                                    __active_13913_to_sparse_13996 = glam_release!(__active_13913_to_sparse_13996, glam_args)
                                    __active_13913_alt_13987 = glam_release!(__active_13913_alt_13987, glam_args)
                                    __active_13913_alt_13987 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_13913, 0), ))
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_f65e89999f314b3dacd5d13a9b171cb6(_active_13913, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_alt_13987, finch_size(_active_13913, 0))
                                else
                                    __active_13913_to_sparse_13996 = glam_release!(__active_13913_to_sparse_13996, glam_args)
                                end
                            else
                                __active_13913_alt_13987 = glam_release!(__active_13913_alt_13987, glam_args)
                                __active_13913_alt_13987 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13873_prev_13912, 0), ))
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_47efae41c03e4fbda2e5f9d2c0163918(__D_bucket_13873_prev_13912, _D_bucket_13873, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_alt_13987, finch_size(__D_bucket_13873_prev_13912, 0))
                            end
                            __active_13913_in_dense_13989 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13913_use_dense_13990, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_abba588cadc746419c589fa9c4b7f26d(__active_13913_use_dense_13990, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __active_13913_in_dense_13989)
                            if __active_13913_use_dense_13990[]
                                __active_13913_use_dense_13990 = glam_release!(__active_13913_use_dense_13990, glam_args)
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_bc72cf9015c44dd68d5842d6dd488262(_active_13913, _D_bucket_13873, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, finch_size(_active_13913, 0))
                                __D_reached_13893_size_13980 = glam_size(_D_reached_13893, 0)
                                ___D_reached_13893_alt_13976_size_13981 = glam_size(__D_reached_13893_alt_13976, 0)
                                __D_reached_13893_est_13982 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                __D_reached_13893_use_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fa2245af2d0949bbb8ad495b4c8e810c(___D_reached_13893_alt_13976_size_13981, __D_reached_13893_size_13980, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_est_13982, __D_reached_13893_use_dense_13979)
                                ___D_reached_13893_alt_13976_size_13981 = glam_release!(___D_reached_13893_alt_13976_size_13981, glam_args)
                                __D_reached_13893_est_13982 = glam_release!(__D_reached_13893_est_13982, glam_args)
                                __D_reached_13893_size_13980 = glam_release!(__D_reached_13893_size_13980, glam_args)
                                if __D_reached_13893_use_dense_13979[]
                                    _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                                    _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13875, 1), ))
                                    __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                    ___D_reached_13893_nnz_count_13955_local_17974 = Finch.Scalar{0, Int64}(0)
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_d73397cd4503497495c30fa93325f429(_active_13913, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_heavy_13895, _G_H_13878, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _D_reached_13893, __D_reached_13893_nnz_count_13955, ___D_reached_13893_nnz_count_13955_local_17974, finch_size(_active_13913, 0), finch_size(_G_L_13875, 1))
                                    ___D_reached_13893_nnz_count_13955_local_17974 = glam_release!(___D_reached_13893_nnz_count_13955_local_17974, glam_args)
                                    __D_reached_13893_use_dense_13979 = glam_release!(__D_reached_13893_use_dense_13979, glam_args)
                                    __D_reached_13893_stored_13983 = glam_nnz(_D_reached_13893, __D_reached_13893_nnz_count_13955, 0)
                                    __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                                    __D_reached_13893_size_13984 = glam_size(_D_reached_13893, 0)
                                    __D_reached_13893_use_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                    __D_reached_13893_to_sparse_13985 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_to_sparse_13985, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_a4c89774f4584a6e926059eba2a52311(__D_reached_13893_stored_13983, __D_reached_13893_size_13984, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_use_dense_13979, __D_reached_13893_to_sparse_13985)
                                    __D_reached_13893_size_13984 = glam_release!(__D_reached_13893_size_13984, glam_args)
                                    __D_reached_13893_stored_13983 = glam_release!(__D_reached_13893_stored_13983, glam_args)
                                    if __D_reached_13893_to_sparse_13985[]
                                        __D_reached_13893_to_sparse_13985 = glam_release!(__D_reached_13893_to_sparse_13985, glam_args)
                                        __D_reached_13893_alt_13976 = glam_release!(__D_reached_13893_alt_13976, glam_args)
                                        __D_reached_13893_alt_13976 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13893, 0), ))
                                        (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fc720ca5decd419ebbef52b554c0c7b8(_D_reached_13893, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13976, finch_size(_D_reached_13893, 0))
                                    else
                                        __D_reached_13893_to_sparse_13985 = glam_release!(__D_reached_13893_to_sparse_13985, glam_args)
                                    end
                                else
                                    __D_reached_13893_alt_13976 = glam_release!(__D_reached_13893_alt_13976, glam_args)
                                    __D_reached_13893_alt_13976 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_13875, 1), ))
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_b8850f0db745457b96351dfc175adc79(_active_13913, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13976, finch_size(_active_13913, 0), finch_size(_G_L_13875, 1))
                                end
                            else
                                __active_13913_use_dense_13990 = glam_release!(__active_13913_use_dense_13990, glam_args)
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_b41db04b75734d9db061874f787b1ade(__active_13913_alt_13987, _D_bucket_13873, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, finch_size(__active_13913_alt_13987, 0))
                                __D_reached_13893_size_13980 = glam_size(_D_reached_13893, 0)
                                ___D_reached_13893_alt_13976_size_13981 = glam_size(__D_reached_13893_alt_13976, 0)
                                __D_reached_13893_est_13982 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                __D_reached_13893_use_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fa2245af2d0949bbb8ad495b4c8e810c(___D_reached_13893_alt_13976_size_13981, __D_reached_13893_size_13980, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_est_13982, __D_reached_13893_use_dense_13979)
                                ___D_reached_13893_alt_13976_size_13981 = glam_release!(___D_reached_13893_alt_13976_size_13981, glam_args)
                                __D_reached_13893_est_13982 = glam_release!(__D_reached_13893_est_13982, glam_args)
                                __D_reached_13893_size_13980 = glam_release!(__D_reached_13893_size_13980, glam_args)
                                if __D_reached_13893_use_dense_13979[]
                                    _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                                    _D_reached_13893 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13875, 1), ))
                                    __D_reached_13893_nnz_count_13955 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                    ___D_reached_13893_nnz_count_13955_local_18300 = Finch.Scalar{0, Int64}(0)
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_nnz_count_13955, ) = kernel_5a25ebedd9f84a3284fd36a922f92ecb(__active_13913_alt_13987, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_heavy_13895, _G_H_13878, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, _D_reached_13893, __D_reached_13893_nnz_count_13955, ___D_reached_13893_nnz_count_13955_local_18300, finch_size(__active_13913_alt_13987, 0), finch_size(_G_L_13875, 1))
                                    ___D_reached_13893_nnz_count_13955_local_18300 = glam_release!(___D_reached_13893_nnz_count_13955_local_18300, glam_args)
                                    __D_reached_13893_use_dense_13979 = glam_release!(__D_reached_13893_use_dense_13979, glam_args)
                                    __D_reached_13893_stored_13983 = glam_nnz(_D_reached_13893, __D_reached_13893_nnz_count_13955, 0)
                                    __D_reached_13893_nnz_count_13955 = glam_release!(__D_reached_13893_nnz_count_13955, glam_args)
                                    __D_reached_13893_size_13984 = glam_size(_D_reached_13893, 0)
                                    __D_reached_13893_use_dense_13979 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                    __D_reached_13893_to_sparse_13985 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_to_sparse_13985, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_a4c89774f4584a6e926059eba2a52311(__D_reached_13893_stored_13983, __D_reached_13893_size_13984, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_use_dense_13979, __D_reached_13893_to_sparse_13985)
                                    __D_reached_13893_size_13984 = glam_release!(__D_reached_13893_size_13984, glam_args)
                                    __D_reached_13893_stored_13983 = glam_release!(__D_reached_13893_stored_13983, glam_args)
                                    if __D_reached_13893_to_sparse_13985[]
                                        __D_reached_13893_to_sparse_13985 = glam_release!(__D_reached_13893_to_sparse_13985, glam_args)
                                        __D_reached_13893_alt_13976 = glam_release!(__D_reached_13893_alt_13976, glam_args)
                                        __D_reached_13893_alt_13976 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_13893, 0), ))
                                        (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_fc720ca5decd419ebbef52b554c0c7b8(_D_reached_13893, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13976, finch_size(_D_reached_13893, 0))
                                    else
                                        __D_reached_13893_to_sparse_13985 = glam_release!(__D_reached_13893_to_sparse_13985, glam_args)
                                    end
                                else
                                    __D_reached_13893_alt_13976 = glam_release!(__D_reached_13893_alt_13976, glam_args)
                                    __D_reached_13893_alt_13976 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_L_13875, 1), ))
                                    (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_5b76be2cf8344ad790fb2d6856b739c3(__active_13913_alt_13987, _D_bucket_13873, _G_L_13875, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_alt_13976, finch_size(__active_13913_alt_13987, 0), finch_size(_G_L_13875, 1))
                                end
                            end
                            __D_reached_13893_in_dense_13978 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_13893_use_dense_13979, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_b7bfffc242824044ad2b0a9f9257ad8a(__D_reached_13893_use_dense_13979, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, __D_reached_13893_in_dense_13978)
                            if __D_reached_13893_use_dense_13979[]
                                __D_reached_13893_use_dense_13979 = glam_release!(__D_reached_13893_use_dense_13979, glam_args)
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_731fb42fd4f741e2bbf7a5852e1f74f3(D, _D_reached_13893, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, finch_size(D, 0))
                            else
                                __D_reached_13893_use_dense_13979 = glam_release!(__D_reached_13893_use_dense_13979, glam_args)
                                (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_e3560794c14445699f4def06175ba82a(D, __D_reached_13893_alt_13976, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_prev_13905, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, finch_size(D, 0))
                            end
                            _changed_13904 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __changed_13904_local_18683 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _changed_13904, _delta_13871, _hi_13892, _lo_13891, _start_13872, D, ) = kernel_d2579266278d4b93aa57a81192c228ad(D, _D_prev_13905, __D_bucket_13873_prev_13912, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_dense_13978, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_reached_13893, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _hi_13892, _lo_13891, _start_13872, _changed_13904, __changed_13904_local_18683, finch_size(D, 0))
                            __changed_13904_local_18683 = glam_release!(__changed_13904_local_18683, glam_args)
                            _D_prev_13905 = glam_release!(_D_prev_13905, glam_args)
                        end
                        _changed_13904 = glam_release!(_changed_13904, glam_args)
                        __D_reached_13893_in_alt_13986 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_13893_in_alt_13986, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_ba3d7fa7f7364e8eac09ce579eb2a510(__D_reached_13893_in_dense_13978, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_dense_13989, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_13893_in_alt_13986)
                        __D_bucket_13873_prev_13912 = glam_release!(__D_bucket_13873_prev_13912, glam_args)
                        __D_reached_13893_in_dense_13978 = glam_release!(__D_reached_13893_in_dense_13978, glam_args)
                        _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
                        _hi_13892 = glam_release!(_hi_13892, glam_args)
                        _lo_13891 = glam_release!(_lo_13891, glam_args)
                        if __D_reached_13893_in_alt_13986[]
                            __D_reached_13893_in_alt_13986 = glam_release!(__D_reached_13893_in_alt_13986, glam_args)
                        else
                            __D_reached_13893_in_alt_13986 = glam_release!(__D_reached_13893_in_alt_13986, glam_args)
                        end
                        __active_13913_in_alt_13997 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13913_in_alt_13997, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_ec1b84d5cf7b408489161f959e0c9d0d(__active_13913_in_dense_13989, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13913_in_alt_13997)
                        __active_13913_in_dense_13989 = glam_release!(__active_13913_in_dense_13989, glam_args)
                        if __active_13913_in_alt_13997[]
                            __active_13913_in_alt_13997 = glam_release!(__active_13913_in_alt_13997, glam_args)
                            _active_13913 = glam_release!(_active_13913, glam_args)
                            _active_13913 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_13913_alt_13987, 0), ))
                            __active_13913_nnz_count_13967 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13913_nnz_count_13967_local_18781 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13913_nnz_count_13967, ) = kernel_468464a07b064946b6198aeac50c753d(__active_13913_alt_13987, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, _active_13913, __active_13913_nnz_count_13967, ___active_13913_nnz_count_13967_local_18781, finch_size(__active_13913_alt_13987, 0))
                            ___active_13913_nnz_count_13967_local_18781 = glam_release!(___active_13913_nnz_count_13967_local_18781, glam_args)
                            __active_13913_nnz_count_13967 = glam_release!(__active_13913_nnz_count_13967, glam_args)
                        else
                            __active_13913_in_alt_13997 = glam_release!(__active_13913_in_alt_13997, glam_args)
                        end
                        break
                    end
                    _changed_13904 = glam_release!(_changed_13904, glam_args)
                    __active_13915_size_14015 = glam_size(_active_13915, 0)
                    _hi_13892 = glam_release!(_hi_13892, glam_args)
                    _lo_13891 = glam_release!(_lo_13891, glam_args)
                    ___active_13915_alt_14010_size_14016 = glam_size(__active_13915_alt_14010, 0)
                    __active_13915_est_14017 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    __active_13915_use_dense_14014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_e6c47c07bf9742aa9c13788a737d81c2(___active_13915_alt_14010_size_14016, __active_13915_size_14015, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_est_14017, __active_13915_use_dense_14014)
                    ___active_13915_alt_14010_size_14016 = glam_release!(___active_13915_alt_14010_size_14016, glam_args)
                    __active_13915_est_14017 = glam_release!(__active_13915_est_14017, glam_args)
                    __active_13915_size_14015 = glam_release!(__active_13915_size_14015, glam_args)
                    if __active_13915_use_dense_14014[]
                        _active_13915 = glam_release!(_active_13915, glam_args)
                        _active_13915 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13873_prev_13914, 0), ))
                        __active_13915_nnz_count_14013 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13915_nnz_count_14013_local_18883 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_nnz_count_14013, ) = kernel_117bc635cf2d4953b0e70b5773ecb985(__D_bucket_13873_prev_13914, _D_bucket_13873, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, D, _active_13915, __active_13915_nnz_count_14013, ___active_13915_nnz_count_14013_local_18883, finch_size(__D_bucket_13873_prev_13914, 0))
                        ___active_13915_nnz_count_14013_local_18883 = glam_release!(___active_13915_nnz_count_14013_local_18883, glam_args)
                        __active_13915_use_dense_14014 = glam_release!(__active_13915_use_dense_14014, glam_args)
                        __active_13915_stored_14018 = glam_nnz(_active_13915, __active_13915_nnz_count_14013, 0)
                        __active_13915_nnz_count_14013 = glam_release!(__active_13915_nnz_count_14013, glam_args)
                        __active_13915_size_14019 = glam_size(_active_13915, 0)
                        __active_13915_use_dense_14014 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13915_to_sparse_14020 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_to_sparse_14020, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_714222c836f54c9b9c0f0a3c720ba6c2(__active_13915_stored_14018, __active_13915_size_14019, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_use_dense_14014, __active_13915_to_sparse_14020)
                        __active_13915_size_14019 = glam_release!(__active_13915_size_14019, glam_args)
                        __active_13915_stored_14018 = glam_release!(__active_13915_stored_14018, glam_args)
                        if __active_13915_to_sparse_14020[]
                            __active_13915_to_sparse_14020 = glam_release!(__active_13915_to_sparse_14020, glam_args)
                            __active_13915_alt_14010 = glam_release!(__active_13915_alt_14010, glam_args)
                            __active_13915_alt_14010 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_13915, 0), ))
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_70ad533a5b714b5286a6ee9cb0ff4e07(_active_13915, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_alt_14010, finch_size(_active_13915, 0))
                        else
                            __active_13915_to_sparse_14020 = glam_release!(__active_13915_to_sparse_14020, glam_args)
                        end
                    else
                        __active_13915_alt_14010 = glam_release!(__active_13915_alt_14010, glam_args)
                        __active_13915_alt_14010 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13873_prev_13914, 0), ))
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_ae50c37ddfe7462db28d97b46323eeb7(__D_bucket_13873_prev_13914, _D_bucket_13873, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_use_dense_14014, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_alt_14010, finch_size(__D_bucket_13873_prev_13914, 0))
                    end
                    __active_13915_in_dense_14012 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, __active_13915_use_dense_14014, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_98cf5acf2fec4fc49a8b3a1cf4b8cdef(__active_13915_use_dense_14014, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __active_13915_in_dense_14012)
                    if __active_13915_use_dense_14014[]
                        __active_13915_use_dense_14014 = glam_release!(__active_13915_use_dense_14014, glam_args)
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_1d835476bab2435dbdbcf4f00ab4f5fb(_active_13915, _D_bucket_13873, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, D, finch_size(_active_13915, 0))
                        __D_reached_heavy_13895_size_14003 = glam_size(_D_reached_heavy_13895, 0)
                        ___D_reached_heavy_13895_alt_13998_size_14004 = glam_size(__D_reached_heavy_13895_alt_13998, 0)
                        __D_reached_heavy_13895_est_14005 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __D_reached_heavy_13895_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_da6910885fbb4966b4ba53cf0b176bda(___D_reached_heavy_13895_alt_13998_size_14004, __D_reached_heavy_13895_size_14003, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_est_14005, __D_reached_heavy_13895_use_dense_14002)
                        ___D_reached_heavy_13895_alt_13998_size_14004 = glam_release!(___D_reached_heavy_13895_alt_13998_size_14004, glam_args)
                        __D_reached_heavy_13895_est_14005 = glam_release!(__D_reached_heavy_13895_est_14005, glam_args)
                        __D_reached_heavy_13895_size_14003 = glam_release!(__D_reached_heavy_13895_size_14003, glam_args)
                        if __D_reached_heavy_13895_use_dense_14002[]
                            _D_reached_heavy_13895 = glam_release!(_D_reached_heavy_13895, glam_args)
                            _D_reached_heavy_13895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_13878, 1), ))
                            __D_reached_heavy_13895_nnz_count_14001 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___D_reached_heavy_13895_nnz_count_14001_local_19329 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_nnz_count_14001, ) = kernel_a8a821c6493d404d9c2f9a63a89772b7(_active_13915, _D_bucket_13873, _G_H_13878, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, D, _D_reached_heavy_13895, __D_reached_heavy_13895_nnz_count_14001, ___D_reached_heavy_13895_nnz_count_14001_local_19329, finch_size(_active_13915, 0), finch_size(_G_H_13878, 1))
                            ___D_reached_heavy_13895_nnz_count_14001_local_19329 = glam_release!(___D_reached_heavy_13895_nnz_count_14001_local_19329, glam_args)
                            __D_reached_heavy_13895_use_dense_14002 = glam_release!(__D_reached_heavy_13895_use_dense_14002, glam_args)
                            __D_reached_heavy_13895_stored_14006 = glam_nnz(_D_reached_heavy_13895, __D_reached_heavy_13895_nnz_count_14001, 0)
                            __D_reached_heavy_13895_nnz_count_14001 = glam_release!(__D_reached_heavy_13895_nnz_count_14001, glam_args)
                            __D_reached_heavy_13895_size_14007 = glam_size(_D_reached_heavy_13895, 0)
                            __D_reached_heavy_13895_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __D_reached_heavy_13895_to_sparse_14008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_to_sparse_14008, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_a2524e84c1d241b7a9c09fdc45a44dd6(__D_reached_heavy_13895_stored_14006, __D_reached_heavy_13895_size_14007, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_use_dense_14002, __D_reached_heavy_13895_to_sparse_14008)
                            __D_reached_heavy_13895_size_14007 = glam_release!(__D_reached_heavy_13895_size_14007, glam_args)
                            __D_reached_heavy_13895_stored_14006 = glam_release!(__D_reached_heavy_13895_stored_14006, glam_args)
                            if __D_reached_heavy_13895_to_sparse_14008[]
                                __D_reached_heavy_13895_to_sparse_14008 = glam_release!(__D_reached_heavy_13895_to_sparse_14008, glam_args)
                                __D_reached_heavy_13895_alt_13998 = glam_release!(__D_reached_heavy_13895_alt_13998, glam_args)
                                __D_reached_heavy_13895_alt_13998 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_heavy_13895, 0), ))
                                (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_5dea6a71c2714fcfad412bf4701e30c2(_D_reached_heavy_13895, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_alt_13998, finch_size(_D_reached_heavy_13895, 0))
                            else
                                __D_reached_heavy_13895_to_sparse_14008 = glam_release!(__D_reached_heavy_13895_to_sparse_14008, glam_args)
                            end
                        else
                            __D_reached_heavy_13895_alt_13998 = glam_release!(__D_reached_heavy_13895_alt_13998, glam_args)
                            __D_reached_heavy_13895_alt_13998 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_13878, 1), ))
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_1abe33810a304473b8674ec7a5a5599b(_active_13915, _D_bucket_13873, _G_H_13878, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_reached_heavy_13895, _G_L_13875, _active_13913, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_alt_13998, finch_size(_active_13915, 0), finch_size(_G_H_13878, 1))
                        end
                    else
                        __active_13915_use_dense_14014 = glam_release!(__active_13915_use_dense_14014, glam_args)
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_c7773a97e1cf4635b7540626fa5f8793(__active_13915_alt_14010, _D_bucket_13873, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_in_dense_14012, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, finch_size(__active_13915_alt_14010, 0))
                        __D_reached_heavy_13895_size_14003 = glam_size(_D_reached_heavy_13895, 0)
                        ___D_reached_heavy_13895_alt_13998_size_14004 = glam_size(__D_reached_heavy_13895_alt_13998, 0)
                        __D_reached_heavy_13895_est_14005 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __D_reached_heavy_13895_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_da6910885fbb4966b4ba53cf0b176bda(___D_reached_heavy_13895_alt_13998_size_14004, __D_reached_heavy_13895_size_14003, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_est_14005, __D_reached_heavy_13895_use_dense_14002)
                        ___D_reached_heavy_13895_alt_13998_size_14004 = glam_release!(___D_reached_heavy_13895_alt_13998_size_14004, glam_args)
                        __D_reached_heavy_13895_est_14005 = glam_release!(__D_reached_heavy_13895_est_14005, glam_args)
                        __D_reached_heavy_13895_size_14003 = glam_release!(__D_reached_heavy_13895_size_14003, glam_args)
                        if __D_reached_heavy_13895_use_dense_14002[]
                            _D_reached_heavy_13895 = glam_release!(_D_reached_heavy_13895, glam_args)
                            _D_reached_heavy_13895 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_H_13878, 1), ))
                            __D_reached_heavy_13895_nnz_count_14001 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___D_reached_heavy_13895_nnz_count_14001_local_19590 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_nnz_count_14001, ) = kernel_a4b59d17123e43a2b35185d83fead3e2(__active_13915_alt_14010, _D_bucket_13873, _G_H_13878, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_in_dense_14012, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, _D_reached_heavy_13895, __D_reached_heavy_13895_nnz_count_14001, ___D_reached_heavy_13895_nnz_count_14001_local_19590, finch_size(__active_13915_alt_14010, 0), finch_size(_G_H_13878, 1))
                            ___D_reached_heavy_13895_nnz_count_14001_local_19590 = glam_release!(___D_reached_heavy_13895_nnz_count_14001_local_19590, glam_args)
                            __D_reached_heavy_13895_use_dense_14002 = glam_release!(__D_reached_heavy_13895_use_dense_14002, glam_args)
                            __D_reached_heavy_13895_stored_14006 = glam_nnz(_D_reached_heavy_13895, __D_reached_heavy_13895_nnz_count_14001, 0)
                            __D_reached_heavy_13895_nnz_count_14001 = glam_release!(__D_reached_heavy_13895_nnz_count_14001, glam_args)
                            __D_reached_heavy_13895_size_14007 = glam_size(_D_reached_heavy_13895, 0)
                            __D_reached_heavy_13895_use_dense_14002 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __D_reached_heavy_13895_to_sparse_14008 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_to_sparse_14008, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_a2524e84c1d241b7a9c09fdc45a44dd6(__D_reached_heavy_13895_stored_14006, __D_reached_heavy_13895_size_14007, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_use_dense_14002, __D_reached_heavy_13895_to_sparse_14008)
                            __D_reached_heavy_13895_size_14007 = glam_release!(__D_reached_heavy_13895_size_14007, glam_args)
                            __D_reached_heavy_13895_stored_14006 = glam_release!(__D_reached_heavy_13895_stored_14006, glam_args)
                            if __D_reached_heavy_13895_to_sparse_14008[]
                                __D_reached_heavy_13895_to_sparse_14008 = glam_release!(__D_reached_heavy_13895_to_sparse_14008, glam_args)
                                __D_reached_heavy_13895_alt_13998 = glam_release!(__D_reached_heavy_13895_alt_13998, glam_args)
                                __D_reached_heavy_13895_alt_13998 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_reached_heavy_13895, 0), ))
                                (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_5dea6a71c2714fcfad412bf4701e30c2(_D_reached_heavy_13895, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_alt_13998, finch_size(_D_reached_heavy_13895, 0))
                            else
                                __D_reached_heavy_13895_to_sparse_14008 = glam_release!(__D_reached_heavy_13895_to_sparse_14008, glam_args)
                            end
                        else
                            __D_reached_heavy_13895_alt_13998 = glam_release!(__D_reached_heavy_13895_alt_13998, glam_args)
                            __D_reached_heavy_13895_alt_13998 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_G_H_13878, 1), ))
                            (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_39c0a5c6b14b4c72b16d06da7ddd55bc(__active_13915_alt_14010, _D_bucket_13873, _G_H_13878, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_in_dense_14012, _D_reached_heavy_13895, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_alt_13998, finch_size(__active_13915_alt_14010, 0), finch_size(_G_H_13878, 1))
                        end
                    end
                    __D_reached_heavy_13895_in_dense_14000 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __D_reached_heavy_13895_use_dense_14002, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_513e64489d9448939004944a5c84528d(__D_reached_heavy_13895_use_dense_14002, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, __D_reached_heavy_13895_in_dense_14000)
                    if __D_reached_heavy_13895_use_dense_14002[]
                        __D_reached_heavy_13895_use_dense_14002 = glam_release!(__D_reached_heavy_13895_use_dense_14002, glam_args)
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_9b1b3877474b47c3b61326f4ab1dca80(D, _D_reached_heavy_13895, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, finch_size(D, 0))
                    else
                        __D_reached_heavy_13895_use_dense_14002 = glam_release!(__D_reached_heavy_13895_use_dense_14002, glam_args)
                        (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, D, ) = kernel_d65caf2ab6c64f36b82cbc68413cb03b(D, __D_reached_heavy_13895_alt_13998, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _delta_13871, _start_13872, finch_size(D, 0))
                    end
                    _remaining_13890 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_13897 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_13889_local_19897 = Finch.Scalar{0, Int64}(0)
                    __start_13872_local_19900 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_13871_local_19903 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_13890_local_19906 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _bucket_13889, _condition_13897, _delta_13871, _start_13872, D, ) = kernel_b928a5b1a69247ca902155e4f9f93a13(_bucket_13889, D, _start_13872, _delta_13871, __D_bucket_13873_prev_13914, __D_reached_13893_alt_13976, __D_reached_heavy_13895_alt_13998, __D_reached_heavy_13895_in_dense_14000, __active_13913_alt_13987, __active_13915_alt_14010, __active_13915_in_dense_14012, _D_bucket_13873, _D_reached_heavy_13895, _G_H_13878, _G_L_13875, _active_13913, _active_13915, _remaining_13890, _condition_13897, __bucket_13889_local_19897, __start_13872_local_19900, __delta_13871_local_19903, __remaining_13890_local_19906, finch_size(D, 0))
                    __bucket_13889_local_19897 = glam_release!(__bucket_13889_local_19897, glam_args)
                    __delta_13871_local_19903 = glam_release!(__delta_13871_local_19903, glam_args)
                    __remaining_13890_local_19906 = glam_release!(__remaining_13890_local_19906, glam_args)
                    __start_13872_local_19900 = glam_release!(__start_13872_local_19900, glam_args)
                    _remaining_13890 = glam_release!(_remaining_13890, glam_args)
                end
                _condition_13897 = glam_release!(_condition_13897, glam_args)
                __D_reached_heavy_13895_in_alt_14009 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_reached_heavy_13895_in_alt_14009, __active_13915_in_dense_14012, D, ) = kernel_8eb66f17152d4e9db1a02e743912bdd3(__D_reached_heavy_13895_in_dense_14000, __active_13915_in_dense_14012, D, __D_reached_heavy_13895_in_alt_14009)
                __D_bucket_13873_prev_13914 = glam_release!(__D_bucket_13873_prev_13914, glam_args)
                __D_reached_13893_alt_13976 = glam_release!(__D_reached_13893_alt_13976, glam_args)
                __D_reached_heavy_13895_alt_13998 = glam_release!(__D_reached_heavy_13895_alt_13998, glam_args)
                __D_reached_heavy_13895_in_dense_14000 = glam_release!(__D_reached_heavy_13895_in_dense_14000, glam_args)
                __active_13913_alt_13987 = glam_release!(__active_13913_alt_13987, glam_args)
                __active_13915_alt_14010 = glam_release!(__active_13915_alt_14010, glam_args)
                _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
                _D_reached_heavy_13895 = glam_release!(_D_reached_heavy_13895, glam_args)
                _G_H_13878 = glam_release!(_G_H_13878, glam_args)
                _G_L_13875 = glam_release!(_G_L_13875, glam_args)
                _active_13913 = glam_release!(_active_13913, glam_args)
                _active_13915 = glam_release!(_active_13915, glam_args)
                _bucket_13889 = glam_release!(_bucket_13889, glam_args)
                _delta_13871 = glam_release!(_delta_13871, glam_args)
                _start_13872 = glam_release!(_start_13872, glam_args)
                if __D_reached_heavy_13895_in_alt_14009[]
                    __D_reached_heavy_13895_in_alt_14009 = glam_release!(__D_reached_heavy_13895_in_alt_14009, glam_args)
                else
                    __D_reached_heavy_13895_in_alt_14009 = glam_release!(__D_reached_heavy_13895_in_alt_14009, glam_args)
                end
                __active_13915_in_alt_14021 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13915_in_alt_14021, D, ) = kernel_868ef252646349c5baef0fc34fbb482f(__active_13915_in_dense_14012, D, __active_13915_in_alt_14021)
                __active_13915_in_dense_14012 = glam_release!(__active_13915_in_dense_14012, glam_args)
                if __active_13915_in_alt_14021[]
                    __active_13915_in_alt_14021 = glam_release!(__active_13915_in_alt_14021, glam_args)
                else
                    __active_13915_in_alt_14021 = glam_release!(__active_13915_in_alt_14021, glam_args)
                end
                break
            end
            _condition_13897 = glam_release!(_condition_13897, glam_args)
            _D_bucket_13873 = glam_release!(_D_bucket_13873, glam_args)
            _D_reached_13893 = glam_release!(_D_reached_13893, glam_args)
            _G_H_13878 = glam_release!(_G_H_13878, glam_args)
            _G_L_13875 = glam_release!(_G_L_13875, glam_args)
            _bucket_13889 = glam_release!(_bucket_13889, glam_args)
            _delta_13871 = glam_release!(_delta_13871, glam_args)
            _start_13872 = glam_release!(_start_13872, glam_args)
        end
    else
        _condition_13900 = glam_release!(_condition_13900, glam_args)
        _init_arg_13909 = glam_size(D, 0)
        _changed_13907 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13907, _init_arg_13909, D, G, ) = kernel_e66d321e13b648febb76def72ce101a3(_init_arg_13909, D, G, _changed_13907)
        while _changed_13907[]
            _changed_13907 = glam_release!(_changed_13907, glam_args)
            _D_prev_13916 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (_D_prev_13916, _init_arg_13909, D, G, ) = kernel_84fea5c75d3a4ab8b89074dd048cb6ae(D, _init_arg_13909, G, _D_prev_13916, finch_size(D, 0))
            _active_13917 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13909[]))), Int(_init_arg_13909[])))
            _init_arg_13909 = glam_release!(_init_arg_13909, glam_args)
            __active_13917_nnz_count_14037 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13917_nnz_count_14037 = glam_release!(__active_13917_nnz_count_14037, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13907 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            _D_new_nnz_count_14025 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            __changed_13907_local_19965 = Finch.Scalar{false, Bool}(false)
            __D_new_nnz_count_14025_local_19968 = Finch.Scalar{0, Int64}(0)
            (_D_prev_13916, _active_13917, _changed_13907, D, D_new, G, _D_new_nnz_count_14025, ) = kernel_8b675c32f9864b38ac82e11d3217102e(D, G, _D_prev_13916, _active_13917, D_new, _changed_13907, _D_new_nnz_count_14025, __changed_13907_local_19965, __D_new_nnz_count_14025_local_19968, finch_size(D, 0))
            __D_new_nnz_count_14025_local_19968 = glam_release!(__D_new_nnz_count_14025_local_19968, glam_args)
            __changed_13907_local_19965 = glam_release!(__changed_13907_local_19965, glam_args)
            _D_new_nnz_count_14025 = glam_release!(_D_new_nnz_count_14025, glam_args)
            _init_arg_14023 = glam_size(D_new, 0)
            _D_new_alt_14022 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_14023[]))), Int(_init_arg_14023[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14023[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14023 = glam_release!(_init_arg_14023, glam_args)
            _D_new_in_dense_14024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, _changed_13907, D, D_new, G, ) = kernel_179e267443bf4114923b2ccd4a6a1e1a(_D_new_alt_14022, _D_prev_13916, _active_13917, _changed_13907, D, D_new, G, _D_new_in_dense_14024)
            _init_arg_14035 = glam_size(_active_13917, 0)
            __active_13917_alt_14034 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_14035[]))), Int(_init_arg_14035[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_14035[])), Finch.PlusOneVector(Int64[])))
            _init_arg_14035 = glam_release!(_init_arg_14035, glam_args)
            __active_13917_in_dense_14036 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, _changed_13907, D, D_new, G, ) = kernel_97aa51bb0f704e58a8dfd1092ec9c8ed(__active_13917_alt_14034, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, _changed_13907, D, D_new, G, __active_13917_in_dense_14036)
            while _changed_13907[]
                _changed_13907 = glam_release!(_changed_13907, glam_args)
                __active_13917_size_14039 = glam_size(_active_13917, 0)
                __active_13917_in_dense_14036 = glam_release!(__active_13917_in_dense_14036, glam_args)
                _D_new_in_dense_14024 = glam_release!(_D_new_in_dense_14024, glam_args)
                ___active_13917_alt_14034_size_14040 = glam_size(__active_13917_alt_14034, 0)
                __active_13917_est_14041 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_13917_use_dense_14038 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13917_alt_14034, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_c5190613c05340189888271f3a4e9b24(___active_13917_alt_14034_size_14040, __active_13917_size_14039, __active_13917_alt_14034, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, __active_13917_est_14041, __active_13917_use_dense_14038)
                ___active_13917_alt_14034_size_14040 = glam_release!(___active_13917_alt_14034_size_14040, glam_args)
                __active_13917_est_14041 = glam_release!(__active_13917_est_14041, glam_args)
                __active_13917_size_14039 = glam_release!(__active_13917_size_14039, glam_args)
                if __active_13917_use_dense_14038[]
                    _active_13917 = glam_release!(_active_13917, glam_args)
                    _active_13917 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_13916, 0), ))
                    __active_13917_nnz_count_14037 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_13917_nnz_count_14037_local_20086 = Finch.Scalar{0, Int64}(0)
                    (__active_13917_alt_14034, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, __active_13917_nnz_count_14037, ) = kernel_a094104baff64ff2b6deb85a5ae99ac7(_D_prev_13916, D, __active_13917_alt_14034, _D_new_alt_14022, D_new, G, _active_13917, __active_13917_nnz_count_14037, ___active_13917_nnz_count_14037_local_20086, finch_size(_D_prev_13916, 0))
                    ___active_13917_nnz_count_14037_local_20086 = glam_release!(___active_13917_nnz_count_14037_local_20086, glam_args)
                    __active_13917_use_dense_14038 = glam_release!(__active_13917_use_dense_14038, glam_args)
                    __active_13917_stored_14042 = glam_nnz(_active_13917, __active_13917_nnz_count_14037, 0)
                    __active_13917_nnz_count_14037 = glam_release!(__active_13917_nnz_count_14037, glam_args)
                    __active_13917_size_14043 = glam_size(_active_13917, 0)
                    __active_13917_use_dense_14038 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13917_to_sparse_14044 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13917_alt_14034, __active_13917_to_sparse_14044, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_73416d65f9b7478f9127d06c34b14e09(__active_13917_stored_14042, __active_13917_size_14043, __active_13917_alt_14034, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, __active_13917_use_dense_14038, __active_13917_to_sparse_14044)
                    __active_13917_size_14043 = glam_release!(__active_13917_size_14043, glam_args)
                    __active_13917_stored_14042 = glam_release!(__active_13917_stored_14042, glam_args)
                    if __active_13917_to_sparse_14044[]
                        __active_13917_to_sparse_14044 = glam_release!(__active_13917_to_sparse_14044, glam_args)
                        __active_13917_alt_14034 = glam_release!(__active_13917_alt_14034, glam_args)
                        __active_13917_alt_14034 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_active_13917, 0), ))
                        (__active_13917_alt_14034, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_ae71e92a06b7433992e28031302970ef(_active_13917, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, D, D_new, G, __active_13917_alt_14034, finch_size(_active_13917, 0))
                    else
                        __active_13917_to_sparse_14044 = glam_release!(__active_13917_to_sparse_14044, glam_args)
                    end
                else
                    __active_13917_alt_14034 = glam_release!(__active_13917_alt_14034, glam_args)
                    __active_13917_alt_14034 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_13916, 0), ))
                    (__active_13917_alt_14034, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_6df396de8ff344da934074c0ca0b255e(_D_prev_13916, D, __active_13917_use_dense_14038, _D_new_alt_14022, _active_13917, D_new, G, __active_13917_alt_14034, finch_size(_D_prev_13916, 0))
                end
                __active_13917_in_dense_14036 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13917_alt_14034, __active_13917_in_dense_14036, __active_13917_use_dense_14038, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_963b8c73fb19491ea666d2bb02d77034(__active_13917_use_dense_14038, __active_13917_alt_14034, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, __active_13917_in_dense_14036)
                if __active_13917_use_dense_14038[]
                    __active_13917_use_dense_14038 = glam_release!(__active_13917_use_dense_14038, glam_args)
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_c68b00763dcd46a9a25d252b161191cd(_active_13917, D, _D_prev_13916, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, D_new, G, finch_size(_active_13917, 0))
                    _D_new_size_14027 = glam_size(D_new, 0)
                    __D_new_alt_14022_size_14028 = glam_size(_D_new_alt_14022, 0)
                    _D_new_est_14029 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _D_new_use_dense_14026 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_689881870d7b40deadebb2fbcb40c0bc(__D_new_alt_14022_size_14028, _D_new_size_14027, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_est_14029, _D_new_use_dense_14026)
                    __D_new_alt_14022_size_14028 = glam_release!(__D_new_alt_14022_size_14028, glam_args)
                    _D_new_est_14029 = glam_release!(_D_new_est_14029, glam_args)
                    _D_new_size_14027 = glam_release!(_D_new_size_14027, glam_args)
                    if _D_new_use_dense_14026[]
                        D_new = glam_release!(D_new, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        _D_new_nnz_count_14025 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __D_new_nnz_count_14025_local_20334 = Finch.Scalar{0, Int64}(0)
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_nnz_count_14025, ) = kernel_71c77da0423d4e73baf9221eb9514242(_active_13917, D, G, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, D_new, _D_new_nnz_count_14025, __D_new_nnz_count_14025_local_20334, finch_size(_active_13917, 0), finch_size(G, 1))
                        __D_new_nnz_count_14025_local_20334 = glam_release!(__D_new_nnz_count_14025_local_20334, glam_args)
                        _D_new_use_dense_14026 = glam_release!(_D_new_use_dense_14026, glam_args)
                        _D_new_stored_14030 = glam_nnz(D_new, _D_new_nnz_count_14025, 0)
                        _D_new_nnz_count_14025 = glam_release!(_D_new_nnz_count_14025, glam_args)
                        _D_new_size_14031 = glam_size(D_new, 0)
                        _D_new_use_dense_14026 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _D_new_to_sparse_14032 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_to_sparse_14032, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_7330829d36e54bf2b3d750c0f547f4cc(_D_new_stored_14030, _D_new_size_14031, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_use_dense_14026, _D_new_to_sparse_14032)
                        _D_new_size_14031 = glam_release!(_D_new_size_14031, glam_args)
                        _D_new_stored_14030 = glam_release!(_D_new_stored_14030, glam_args)
                        if _D_new_to_sparse_14032[]
                            _D_new_to_sparse_14032 = glam_release!(_D_new_to_sparse_14032, glam_args)
                            _D_new_alt_14022 = glam_release!(_D_new_alt_14022, glam_args)
                            _D_new_alt_14022 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D_new, 0), ))
                            (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_5042a5b545c84816a09037bd3e86d1b2(D_new, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, G, _D_new_alt_14022, finch_size(D_new, 0))
                        else
                            _D_new_to_sparse_14032 = glam_release!(_D_new_to_sparse_14032, glam_args)
                        end
                    else
                        _D_new_alt_14022 = glam_release!(_D_new_alt_14022, glam_args)
                        _D_new_alt_14022 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_c8136f70273047e89da1b78ef5bb5215(_active_13917, D, G, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_use_dense_14026, _D_prev_13916, D_new, _D_new_alt_14022, finch_size(_active_13917, 0), finch_size(G, 1))
                    end
                else
                    __active_13917_use_dense_14038 = glam_release!(__active_13917_use_dense_14038, glam_args)
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_47c71ebeff744d35ba18e2615fdf701b(__active_13917_alt_14034, D, _D_prev_13916, __active_13917_in_dense_14036, _D_new_alt_14022, _active_13917, D_new, G, finch_size(__active_13917_alt_14034, 0))
                    _D_new_size_14027 = glam_size(D_new, 0)
                    __D_new_alt_14022_size_14028 = glam_size(_D_new_alt_14022, 0)
                    _D_new_est_14029 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _D_new_use_dense_14026 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_689881870d7b40deadebb2fbcb40c0bc(__D_new_alt_14022_size_14028, _D_new_size_14027, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_est_14029, _D_new_use_dense_14026)
                    __D_new_alt_14022_size_14028 = glam_release!(__D_new_alt_14022_size_14028, glam_args)
                    _D_new_est_14029 = glam_release!(_D_new_est_14029, glam_args)
                    _D_new_size_14027 = glam_release!(_D_new_size_14027, glam_args)
                    if _D_new_use_dense_14026[]
                        D_new = glam_release!(D_new, glam_args)
                        D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                        _D_new_nnz_count_14025 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __D_new_nnz_count_14025_local_20485 = Finch.Scalar{0, Int64}(0)
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_nnz_count_14025, ) = kernel_2029b3c472ff4723b103df1a5a0197e3(__active_13917_alt_14034, D, G, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D_new, _D_new_nnz_count_14025, __D_new_nnz_count_14025_local_20485, finch_size(__active_13917_alt_14034, 0), finch_size(G, 1))
                        __D_new_nnz_count_14025_local_20485 = glam_release!(__D_new_nnz_count_14025_local_20485, glam_args)
                        _D_new_use_dense_14026 = glam_release!(_D_new_use_dense_14026, glam_args)
                        _D_new_stored_14030 = glam_nnz(D_new, _D_new_nnz_count_14025, 0)
                        _D_new_nnz_count_14025 = glam_release!(_D_new_nnz_count_14025, glam_args)
                        _D_new_size_14031 = glam_size(D_new, 0)
                        _D_new_use_dense_14026 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        _D_new_to_sparse_14032 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_to_sparse_14032, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_7330829d36e54bf2b3d750c0f547f4cc(_D_new_stored_14030, _D_new_size_14031, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_use_dense_14026, _D_new_to_sparse_14032)
                        _D_new_size_14031 = glam_release!(_D_new_size_14031, glam_args)
                        _D_new_stored_14030 = glam_release!(_D_new_stored_14030, glam_args)
                        if _D_new_to_sparse_14032[]
                            _D_new_to_sparse_14032 = glam_release!(_D_new_to_sparse_14032, glam_args)
                            _D_new_alt_14022 = glam_release!(_D_new_alt_14022, glam_args)
                            _D_new_alt_14022 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(D_new, 0), ))
                            (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_5042a5b545c84816a09037bd3e86d1b2(D_new, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, G, _D_new_alt_14022, finch_size(D_new, 0))
                        else
                            _D_new_to_sparse_14032 = glam_release!(_D_new_to_sparse_14032, glam_args)
                        end
                    else
                        _D_new_alt_14022 = glam_release!(_D_new_alt_14022, glam_args)
                        _D_new_alt_14022 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(G, 1), ))
                        (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_874b682358ac4132a1cf363c37a4f384(__active_13917_alt_14034, D, G, __active_13917_in_dense_14036, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D_new, _D_new_alt_14022, finch_size(__active_13917_alt_14034, 0), finch_size(G, 1))
                    end
                end
                _D_new_in_dense_14024 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_new_use_dense_14026, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_02dd58bd0f51438f914d11ad496e3b39(_D_new_use_dense_14026, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_prev_13916, _active_13917, D, D_new, G, _D_new_in_dense_14024)
                if _D_new_use_dense_14026[]
                    _D_new_use_dense_14026 = glam_release!(_D_new_use_dense_14026, glam_args)
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_138deedcb841450eb939b76cb9d228a3(D, D_new, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, G, finch_size(D, 0))
                else
                    _D_new_use_dense_14026 = glam_release!(_D_new_use_dense_14026, glam_args)
                    (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, D, D_new, G, ) = kernel_28cd8f42b563413693361886a106d06b(D, _D_new_alt_14022, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_in_dense_14024, _D_prev_13916, _active_13917, D_new, G, finch_size(D, 0))
                end
                _changed_13907 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_13907_local_20658 = Finch.Scalar{false, Bool}(false)
                (__active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _D_prev_13916, _active_13917, _changed_13907, D, D_new, G, ) = kernel_618bd9b6daf2473e8f74301d24727a90(D, _D_prev_13916, __active_13917_alt_14034, __active_13917_in_dense_14036, _D_new_alt_14022, _D_new_in_dense_14024, _active_13917, D_new, G, _changed_13907, __changed_13907_local_20658, finch_size(D, 0))
                __changed_13907_local_20658 = glam_release!(__changed_13907_local_20658, glam_args)
            end
            _changed_13907 = glam_release!(_changed_13907, glam_args)
            _D_new_in_alt_14033 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13917_in_dense_14036, _D_new_in_alt_14033, D, ) = kernel_83f50f3f34864ae89aba1e73f41d77f6(_D_new_in_dense_14024, __active_13917_in_dense_14036, D, _D_new_in_alt_14033)
            __active_13917_alt_14034 = glam_release!(__active_13917_alt_14034, glam_args)
            _D_new_alt_14022 = glam_release!(_D_new_alt_14022, glam_args)
            _D_new_in_dense_14024 = glam_release!(_D_new_in_dense_14024, glam_args)
            _D_prev_13916 = glam_release!(_D_prev_13916, glam_args)
            _active_13917 = glam_release!(_active_13917, glam_args)
            D_new = glam_release!(D_new, glam_args)
            if _D_new_in_alt_14033[]
                _D_new_in_alt_14033 = glam_release!(_D_new_in_alt_14033, glam_args)
            else
                _D_new_in_alt_14033 = glam_release!(_D_new_in_alt_14033, glam_args)
            end
            __active_13917_in_alt_14045 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13917_in_alt_14045, D, ) = kernel_868ef252646349c5baef0fc34fbb482f(__active_13917_in_dense_14036, D, __active_13917_in_alt_14045)
            __active_13917_in_dense_14036 = glam_release!(__active_13917_in_dense_14036, glam_args)
            if __active_13917_in_alt_14045[]
                __active_13917_in_alt_14045 = glam_release!(__active_13917_in_alt_14045, glam_args)
            else
                __active_13917_in_alt_14045 = glam_release!(__active_13917_in_alt_14045, glam_args)
            end
            break
        end
        _changed_13907 = glam_release!(_changed_13907, glam_args)
        _init_arg_13909 = glam_release!(_init_arg_13909, glam_args)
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
