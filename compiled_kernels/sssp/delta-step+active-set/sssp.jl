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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13406 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13407 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#13406_local#13509 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#13407, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_00cd6f9c247f4ebc9e86897c0fb84bde(v0,v1,v2,v3,v4,v5,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#13379_local#13524 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#13378, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_4604a7432ab7465fb0395d8484daab52(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13388 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13405 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13378_local#13547 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#13388_local#13550 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#13380, #condition#13405, #delta#13378, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{true, Bool}(true)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_82be7e824c9c43f0bc8e2d29311050ce(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v7 .= 0.0
        v7[] := v1[]
        v8 .= true
        for v13 = 1:v9
            for v14 = 1:v10
                let v15 = v0[v14,v13]
                    v8[] &= Finch.or(isequal(v15,Inf),!((v7[] <= v15)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v8[]
        return v2,v6,v1,v3,v4,v0
    end
end)

# block kernel 3
# arguments: #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13390 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13395 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13380, #bucket#13389, #condition#13395, #delta#13378, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e7a901cb197d46a6808dcc4292d252f3(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13408 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13418_alt#13435, #active#13418, #bucket#13389, #changed#13408, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_5551e2beb27a4a428a741119b2b491e5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13393 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13408 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13391_local#13675 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13392_local#13678 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13408_local#13681 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_in_dense#13437, #active#13418, #bucket#13389, #changed#13408, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_25e61378f9d542aeadba01a2b5f7aa8f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= 0.0
        v14[] := v1[]
        v15 .= 0.0
        v15[] := v2[]
        v9 .= Inf
        v10 .= Inf
        for v25 = 1:v17
            let v26 = v0[v25]
                v9[v25] <<Finch.initwrite(Inf)>>= v26
                v10[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v14[]),(v26 < v15[])),v26,Inf)
            end
        end
        v11 .= Inf
        for v27 = 1:v17
            let v28 = v10[v27]
                if !isequal(v28,Inf)
                    for v29 = 1:v17
                        let v30 = v3[v29,v27]
                            if !isequal((v28 + v30),Inf)
                                v11[v29] <<min>>= (v28 + v30)
                            end
                        end
                    end
                end
            end
        end
        for v31 = 1:v17
            v0[v31] <<min>>= v11[v31]
        end
        v16 .= false
        for v32 = 1:v17
            v16[] |= !isequal(v0[v32],v9[v32])
        end
        v13[] := true
        v12 .= false
        v12[] := v16[]
        return v10,v4,v13,v5,v6,v12,v7,v2,v1,v8,v0,v3
    end
end)

# block kernel 6
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13391_local#13754 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13392_local#13757 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = 1
    Finch.@finch_kernel function kernel_ac87844d9dec40a6bdcf5b107bf9d18b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= 0.0
        v12[] := v1[]
        v13 .= 0.0
        v13[] := v2[]
        v10 .= Inf
        v11 .= Inf
        for v22 = 1:v14
            let v23 = v0[v22]
                v10[v22] <<Finch.initwrite(Inf)>>= v23
                v11[v22] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v23 >= v12[]),(v23 < v13[])),v23,Inf)
            end
        end
        return v3,v4,v11,v10,v5,v6,v7,v2,v1,v8,v0,v9
    end
end)

# block kernel 7
# arguments: ###active#13418_alt#13435_size#13441 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13418_size#13440 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_est#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13418_use_dense#13439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_use_dense#13439, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2eb59f679c5a4156a1475f76e6ce2687(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 8
# arguments: ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13418_nnz_count#13438 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13418_nnz_count#13438_local#13858 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G, ##active#13418_nnz_count#13438
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_e80833c3e88d4a7ab95ebe5971f85ef5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        for v22 = 1:v14
            let v23 = v1[v22]
                let v24 = v0[v22]
                    v11[v22] := !isequal(v24,v23)
                    v13[] += !isequal(!isequal(v24,v23),false)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v1,v3,v11,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 9
# arguments: ##active#13418_stored#13443 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13418_size#13444 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_use_dense#13439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13418_to_sparse#13445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_to_sparse#13445, ##active#13418_use_dense#13439, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8fc1f7fdd5784203b71bad2a184f9430(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * v1[]))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v15,v14,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 10
# arguments: #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_use_dense#13439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_use_dense#13439, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_a03cb36753da456d8125b1fc4444c4fb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,false)
                    v12[v21] <<Finch.initwrite(false)>>= v22
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_use_dense#13439 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_use_dense#13439, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_0c3834876147448f951f18fa8c8183a7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v21 = 1:v13
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(!isequal(v23,v22),false)
                        v12[v21] <<Finch.initwrite(false)>>= !isequal(v23,v22)
                    end
                end
            end
        end
        return v0,v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#13418_use_dense#13439 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_in_dense#13437, ##active#13418_use_dense#13439, #D_bucket#13380, #D_prev#13409, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_268a8bbe027141359f9f30e94118c4b9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v13,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13393 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_in_dense#13437, #D_prev#13409, #D_reached#13393, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_dcc9fb17a9b44b4ca1ac19a552c34211(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    if v25
                        v2[v23] := v24
                    end
                    if !isequal(v25,false)
                        if !isequal(v24,Inf)
                            for v26 = 1:v18
                                let v27 = v3[v26,v23]
                                    if !isequal((ifelse(v25,0,Inf) + v24 + v27),Inf)
                                        v13[v26] <<min>>= (ifelse(v25,0,Inf) + v24 + v27)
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
# arguments: ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13393 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_in_dense#13437, #D_prev#13409, #D_reached#13393, #active#13418, #bucket#13389, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_be6686009606431084c30f034e9249a2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v23 = 1:v14
            let v24 = v1[v23]
                let v25 = v0[v23]
                    if v25
                        v2[v23] := v24
                    end
                    if !isequal(v25,false)
                        if !isequal(v24,Inf)
                            for v26 = 1:v18
                                let v27 = v3[v26,v23]
                                    if !isequal((ifelse(v25,0,Inf) + v24 + v27),Inf)
                                        v13[v26] <<min>>= (ifelse(v25,0,Inf) + v24 + v27)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13393 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13409 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13417 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13392 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13391 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13408 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13408_local#14125 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13417, ##active#13418_alt#13435, ##active#13418_in_dense#13437, #active#13418, #bucket#13389, #changed#13408, #delta#13378, #hi#13392, #lo#13391, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_682aeaf0bde7407f9484fc219d3c9424(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        v14 .= false
        for v24 = 1:v15
            v14[] |= !isequal(v0[v24],v2[v24])
        end
        v13 .= false
        v13[] := v14[]
        return v3,v4,v5,v6,v7,v13,v8,v9,v10,v11,v0,v12
    end
end)

# block kernel 16
# arguments: ##active#13418_in_dense#13437 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13418_in_alt#13446 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13418_alt#13435, ##active#13418_in_alt#13446, #active#13418, #bucket#13389, #delta#13378, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_7239baa993dd4a2b9cc110d6943fac76(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13418_nnz_count#13438 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13418_nnz_count#13438_local#14150 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13418_alt#13435, #active#13418, #bucket#13389, #delta#13378, #start#13379, D, G, ##active#13418_nnz_count#13438
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_d6da9ce158bb4fa1bb8b9e34eae504d1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= false
        v8 .= 0
        for v14 = 1:v9
            let v15 = v0[v14]
                v6[v14] <<Finch.initwrite(false)>>= v15
                v8[] += !isequal(v15,false)
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v0,v6,v1,v2,v3,v4,v5,v7
    end
end)

# block kernel 18
# arguments: #bucket#13389 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13418_alt#13435 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #active#13418 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13390 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13395 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13389_local#13708 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13379_local#13711 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13378_local#13714 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13390_local#13717 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13418_alt#13435, #active#13418, #bucket#13389, #condition#13395, #delta#13378, #start#13379, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_722813bb425a43799226b45838525205(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v9 .= 0
        v9[] := v0[]
        v10 .= Inf
        v10[] := v2[]
        v11 .= 0.0
        v11[] := v3[]
        v9[] += 1
        v12 .= 0
        for v18 = 1:v13
            let v19 = v1[v18]
                v12[] += Finch.and((v19 >= (v10[] + (v9[] * v11[]))),!isequal(v19,Inf))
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
# arguments: #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13397 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13378_local#13605 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13380, #G_H#13385, #G_L#13382, #bucket#13396, #condition#13404, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_b14b5361396d454ba1f6f0ac44a56795(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v10 .= 0.0
        v10[] := v0[]
        v5 .= Inf
        v6 .= Inf
        for v19 = 1:v11
            for v20 = 1:v12
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v10[] <= v21)),v21,Inf),Inf)
                        v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v10[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v10[] <= v21),v21,Inf),Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v10[] <= v21),v21,Inf)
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
# arguments: #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13380, #G_H#13385, #G_L#13382, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_c227b93da667450dac2e39d5a93af491(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13398_local#14208 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13399_local#14211 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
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
    Finch.@finch_kernel function kernel_cc840c36944147f79e48306272135a15(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

# block kernel 22
# arguments: #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13429 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13419, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #bucket#13396, #delta#13378, #hi#13399, #init_arg#13429, #lo#13398, #start#13379, D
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
    Finch.@finch_kernel function kernel_ac31c7c7138946f99f3117caba5be8c3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v20 = 1:v12
            v11[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v11,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 23
# arguments: #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13411_local#14289 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13419, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ce6038bd559f4672a5103db5788305fa(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v12 .= Inf
        for v25 = 1:v15
            let v26 = v0[v25]
                if !isequal(v26,Inf)
                    for v27 = 1:v17
                        let v28 = v1[v27,v25]
                            if !isequal((v26 + v28),Inf)
                                v12[v27] <<min>>= (v26 + v28)
                            end
                        end
                    end
                end
            end
        end
        for v29 = 1:v17
            v2[v29] <<min>>= v12[v29]
        end
        v14 .= false
        for v30 = 1:v17
            v14[] |= !isequal(v2[v30],v3[v30])
        end
        v13 .= false
        v13[] := v14[]
        return v4,v0,v5,v1,v6,v7,v13,v8,v9,v10,v11,v2
    end
end)

# block kernel 24
# arguments: ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_in_dense#13449, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1aec67b92601422985142f855ac1547b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13398_local#14367 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13399_local#14370 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
    Finch.@finch_kernel function kernel_0daa29e0a954426b9c9ffda1872ff29e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v13 .= 0.0
        v13[] := v1[]
        v14 .= 0.0
        v14[] := v2[]
        v11 .= Inf
        v12 .= Inf
        for v25 = 1:v15
            let v26 = v0[v25]
                v11[v25] <<Finch.initwrite(Inf)>>= v26
                v12[v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v26 >= v13[]),(v26 < v14[])),v26,Inf)
            end
        end
        return v3,v4,v12,v11,v5,v6,v7,v8,v9,v2,v1,v10,v0
    end
end)

# block kernel 26
# arguments: ###active#13420_alt#13447_size#13453 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13420_size#13452 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_est#13454 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13420_use_dense#13451 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_use_dense#13451, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b7f77d2087f04bf98189486473cf41d6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(v0[],v1[])
        v16[] := (v15[] > (0.04 * v1[]))
        return v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 27
# arguments: ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13420_nnz_count#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13420_nnz_count#13450_local#14480 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D, ##active#13420_nnz_count#13450
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_26725746ae174ece943eb9a1385bb52b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14 .= 0
        for v25 = 1:v15
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v12[v25] := !isequal(v27,v26)
                    v14[] += !isequal(!isequal(v27,v26),false)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v2,v1,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 28
# arguments: ##active#13420_stored#13455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13420_size#13456 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13451 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13420_to_sparse#13457 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_to_sparse#13457, ##active#13420_use_dense#13451, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_109d807c1fbf47c99c5caaac0f025bed(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * v1[]))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v3,v16,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 29
# arguments: #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13451 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_use_dense#13451, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_aae5d27b28e848c0b1af12fe0b215406(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v13[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v13,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13451 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_use_dense#13451, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_3e3f182997cf459d803ec7f167515c90(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= false
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(!isequal(v26,v25),false)
                        v13[v24] <<Finch.initwrite(false)>>= !isequal(v26,v25)
                    end
                end
            end
        end
        return v0,v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#13420_use_dense#13451 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_in_dense#13449, ##active#13420_use_dense#13451, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_2086718e5b7a49ab9761492f7bf02af5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_in_dense#13449, #D_bucket#13380, #D_prev#13412, #D_reached#13400, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_57943568ef1e4152ad97a61f95ef5517(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v19)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if v28
                        v2[v26] := v27
                    end
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v19
                                let v30 = v3[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v14[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_in_dense#13449, #D_bucket#13380, #D_prev#13412, #D_reached#13400, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_2e0f0f0198e84af99b05666f65af01ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v19)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if v28
                        v2[v26] := v27
                    end
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v19
                                let v30 = v3[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v14[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13447 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13411_local#14778 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13419, ##active#13420_alt#13447, ##active#13420_in_dense#13449, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_7b7110cb6ae94bffb24d053a7f3c8492(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v28 = 1:v17
            v0[v28] <<min>>= v1[v28]
        end
        v16 .= false
        for v29 = 1:v17
            v16[] |= !isequal(v0[v29],v2[v29])
        end
        v15 .= false
        v15[] := v16[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v15,v11,v12,v13,v14,v0
    end
end)

# block kernel 35
# arguments: ##active#13420_in_dense#13449 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_alt#13458 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13420_in_alt#13458, #D_bucket#13380, #G_H#13385, #G_L#13382, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_19b37f030f214e27ad2ac2639cc918a1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13431 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13421, #D_bucket#13380, #G_H#13385, #G_L#13382, #bucket#13396, #delta#13378, #init_arg#13431, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = 1
    Finch.@finch_kernel function kernel_9a4c52aec489433fa8a71167c6994f3f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v16 = 1:v9
            v8[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        return v8,v0,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 37
# arguments: #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #init_arg#13431 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#13402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13397 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13396_local#14846 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13379_local#14849 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13378_local#14852 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13397_local#14855 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13421, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13422, #bucket#13396, #condition#13404, #delta#13378, #init_arg#13431, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a2cc48b7ffa7451f99c54d4398d31ab8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v13 .= 0
        v13[] := v3[]
        v14 .= Inf
        v14[] := v4[]
        v15 .= 0.0
        v15[] := v5[]
        v10 .= Inf
        for v26 = 1:v17
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v19
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v10[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        for v30 = 1:v19
            v2[v30] <<min>>= v10[v30]
        end
        v13[] += 1
        v16 .= 0
        for v31 = 1:v19
            let v32 = v2[v31]
                v16[] += Finch.and((v32 >= (v14[] + (v13[] * v15[]))),!isequal(v32,Inf))
            end
        end
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= (v16[] > 0)
        v3 .= 0
        v3[] := v13[]
        return v6,v0,v1,v7,v8,v3,v12,v5,v9,v4,v2
    end
end)

# block kernel 38
# arguments: ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13404 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13422_alt#13470, ##active#13422_in_dense#13472, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #condition#13404, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_35f8e2be14ef460186d34532f373e247(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_8120db082dc74c209968a623a121b351(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13398_local#15001 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13399_local#15004 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13411_local#15007 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_dense#13461, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{0.0, Float64}(0.0)
        v20 = Finch.Scalar{0.0, Float64}(0.0)
        v21 = Finch.Scalar{false, Bool}(false)
        v22 = 1
    Finch.@finch_kernel function kernel_3b3513dc5a7949c28c33784771bd4616(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
        v19 .= 0.0
        v19[] := v1[]
        v20 .= 0.0
        v20[] := v2[]
        v13 .= Inf
        v14 .= Inf
        for v36 = 1:v22
            let v37 = v0[v36]
                v13[v36] <<Finch.initwrite(Inf)>>= v37
                v14[v36] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v19[]),(v37 < v20[])),v37,Inf)
            end
        end
        v15 .= Inf
        v16 .= Inf
        for v38 = 1:v22
            let v39 = v14[v38]
                v15[v38] <<Finch.initwrite(Inf)>>= v39
                if !isequal(v39,Inf)
                    for v40 = 1:v22
                        let v41 = v3[v40,v38]
                            if !isequal((v39 + v41),Inf)
                                v16[v40] <<min>>= (v39 + v41)
                            end
                        end
                    end
                end
            end
        end
        for v42 = 1:v22
            v0[v42] <<min>>= v16[v42]
        end
        v21 .= false
        for v43 = 1:v22
            v21[] |= !isequal(v0[v43],v13[v43])
        end
        v18[] := true
        v17 .= false
        v17[] := v21[]
        return v15,v4,v5,v18,v6,v14,v7,v3,v8,v9,v10,v17,v11,v2,v1,v12,v0
    end
end)

# block kernel 41
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13398_local#15057 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13399_local#15060 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_0fa47cbf54514a0fb9714b9e218787c7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= 0.0
        v16[] := v1[]
        v17 .= 0.0
        v17[] := v2[]
        v14 .= Inf
        v15 .= Inf
        for v31 = 1:v18
            let v32 = v0[v31]
                v14[v31] <<Finch.initwrite(Inf)>>= v32
                v15[v31] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v32 >= v16[]),(v32 < v17[])),v32,Inf)
            end
        end
        return v3,v4,v5,v6,v15,v14,v7,v8,v9,v10,v11,v12,v2,v1,v13,v0
    end
end)

# block kernel 42
# arguments: ###active#13420_alt#13459_size#13464 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13420_size#13463 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_est#13465 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13420_use_dense#13462 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_use_dense#13462, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_897f6c3eac3b4bc585c47d334f1be7bf(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 43
# arguments: ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13420_nnz_count#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13420_nnz_count#13450_local#15203 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D, ##active#13420_nnz_count#13450
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v16 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_02ed66adde5749db9f4b798bad2c0e25(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= 0
        for v31 = 1:v18
            let v32 = v1[v31]
                let v33 = v0[v31]
                    v15[v31] := !isequal(v33,v32)
                    v17[] += !isequal(!isequal(v33,v32),false)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v0,v2,v3,v4,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ##active#13420_stored#13466 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13420_size#13467 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13420_to_sparse#13468 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_to_sparse#13468, ##active#13420_use_dense#13462, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_0cbe0238b0b54be182cc8a9f7924d317(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 45
# arguments: #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_use_dense#13462, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_912f3f1fe0a34f1a88079687096598c8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            let v31 = v0[v30]
                if !isequal(v31,false)
                    v16[v30] <<Finch.initwrite(false)>>= v31
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_use_dense#13462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_use_dense#13462, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_e63a1a8d2cbb4bfe867ff4c876e1f159(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v30 = 1:v17
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(!isequal(v32,v31),false)
                        v16[v30] <<Finch.initwrite(false)>>= !isequal(v32,v31)
                    end
                end
            end
        end
        return v0,v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#13420_use_dense#13462 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_dense#13461, ##active#13420_use_dense#13462, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_de6535f7c49a448097c60758d6fad0ff(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_dense#13461, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #D_reached#13400, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_127939e2850c487c813c77ad542c7696(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if v34
                        v2[v32] := v33
                    end
                    if !isequal(v34,false)
                        if !isequal(v33,Inf)
                            for v35 = 1:v22
                                let v36 = v3[v35,v32]
                                    if !isequal((ifelse(v34,0,Inf) + v33 + v36),Inf)
                                        v17[v35] <<min>>= (ifelse(v34,0,Inf) + v33 + v36)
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
# arguments: ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_dense#13461, ##active#13422_alt#13470, #D_bucket#13380, #D_prev#13412, #D_reached#13400, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_3dddd8d337794b94ba59d4f52ddd566e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v1[v32]
                let v34 = v0[v32]
                    if v34
                        v2[v32] := v33
                    end
                    if !isequal(v34,false)
                        if !isequal(v33,Inf)
                            for v35 = 1:v22
                                let v36 = v3[v35,v32]
                                    if !isequal((ifelse(v34,0,Inf) + v33 + v36),Inf)
                                        v17[v35] <<min>>= (ifelse(v34,0,Inf) + v33 + v36)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13400 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13412 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13419 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13398 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13411_local#15564 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13380_prev#13419, ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_dense#13461, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #changed#13411, #delta#13378, #hi#13399, #lo#13398, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_56d1ee328e5a407b89b0a4c9c8576b7e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        for v34 = 1:v20
            v0[v34] <<min>>= v1[v34]
        end
        v19 .= false
        for v35 = 1:v20
            v19[] |= !isequal(v0[v35],v2[v35])
        end
        v18 .= false
        v18[] := v19[]
        return v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v18,v14,v15,v16,v17,v0
    end
end)

# block kernel 51
# arguments: ##active#13420_in_dense#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_in_alt#13469 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13420_in_alt#13469, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_cc524d6b01bf4582b6ecdb1e61541d1e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13420_nnz_count#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13420_nnz_count#13450_local#15605 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D, ##active#13420_nnz_count#13450
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_5250bca054534c18a7d9692435162186(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= false
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                v11[v25] <<Finch.initwrite(false)>>= v26
                v13[] += !isequal(v26,false)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 53
# arguments: ###active#13422_alt#13470_size#13476 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13422_size#13475 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_est#13477 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13422_use_dense#13474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_use_dense#13474, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9b9f2df719a6406ea9dd00a0f933775a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13422_nnz_count#13473 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13422_nnz_count#13473_local#15689 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D, ##active#13422_nnz_count#13473
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_011877b55dac4c1685741d1feb1caca7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= 0
        for v25 = 1:v14
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v11[v25] := !isequal(v27,v26)
                    v13[] += !isequal(!isequal(v27,v26),false)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10,v12
    end
end)

# block kernel 55
# arguments: ##active#13422_stored#13478 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13422_size#13479 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_use_dense#13474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13422_to_sparse#13480 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_to_sparse#13480, ##active#13422_use_dense#13474, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1ea825ebf6984f28a4a40d54b166e609(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * v1[]))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 56
# arguments: #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_use_dense#13474 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_use_dense#13474, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_3638a94e85f644a298a75dbbe0948c38(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            let v25 = v0[v24]
                if !isequal(v25,false)
                    v12[v24] <<Finch.initwrite(false)>>= v25
                end
            end
        end
        return v1,v2,v12,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_use_dense#13474 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_use_dense#13474, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_e5ee6938da7a4c13a8f122b1d73702f6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= false
        for v24 = 1:v13
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(!isequal(v26,v25),false)
                        v12[v24] <<Finch.initwrite(false)>>= !isequal(v26,v25)
                    end
                end
            end
        end
        return v0,v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#13422_use_dense#13474 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_in_dense#13472, ##active#13422_use_dense#13474, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a1fa8860c044427da9e3b6c22db55b51(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 59
# arguments: #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_in_dense#13472, #D_bucket#13380, #D_reached_heavy#13402, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_4777cf96933d4d2bb5c2019d7e677b11(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if v28
                        v2[v26] := v27
                    end
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v18
                                let v30 = v3[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v13[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_in_dense#13472, #D_bucket#13380, #D_reached_heavy#13402, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_49cade2163754f7abf5c672136d66c88(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v1[v26]
                let v28 = v0[v26]
                    if v28
                        v2[v26] := v27
                    end
                    if !isequal(v28,false)
                        if !isequal(v27,Inf)
                            for v29 = 1:v18
                                let v30 = v3[v29,v26]
                                    if !isequal((ifelse(v28,0,Inf) + v27 + v30),Inf)
                                        v13[v29] <<min>>= (ifelse(v28,0,Inf) + v27 + v30)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13402 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13396 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13379 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13378 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13380_prev#13421 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13420_alt#13459 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_alt#13470 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13380 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13385 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13382 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13420 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #active#13422 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #remaining#13397 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13404 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13396_local#15982 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13379_local#15985 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13378_local#15988 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13397_local#15991 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13380_prev#13421, ##active#13420_alt#13459, ##active#13422_alt#13470, ##active#13422_in_dense#13472, #D_bucket#13380, #G_H#13385, #G_L#13382, #active#13420, #active#13422, #bucket#13396, #condition#13404, #delta#13378, #start#13379, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_5229f72022164d8f9c984342b216d0e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v16 .= 0
        v16[] := v2[]
        v17 .= Inf
        v17[] := v3[]
        v18 .= 0.0
        v18[] := v4[]
        for v32 = 1:v20
            v0[v32] <<min>>= v1[v32]
        end
        v16[] += 1
        v19 .= 0
        for v33 = 1:v20
            let v34 = v0[v33]
                v19[] += Finch.and((v34 >= (v17[] + (v16[] * v18[]))),!isequal(v34,Inf))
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
# arguments: ##active#13422_in_dense#13472 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13422_in_alt#13481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13422_in_alt#13481, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4f82738b478a4b93a8752c9caf233cca(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#13416 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13414 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13414, #init_arg#13416, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aa505eea5eb945cd98a586d33a32da4d(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13416 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#13423, #init_arg#13416, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = 1
    Finch.@finch_kernel function kernel_c687689d10b44b4da63ae437fcf41771(v0,v1,v2,v3,v4)
        v3 .= Inf
        for v8 = 1:v4
            v3[v8] <<Finch.initwrite(Inf)>>= v0[v8]
        end
        return v3,v1,v0,v2
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13414_local#16040 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#13423, #active#13424, #changed#13414, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
    Finch.@finch_kernel function kernel_9da855e5993942efa3dd590a798c546b(v0,v1,v2,v3,v4,v5,v6,v7)
        v4 .= Inf
        for v13 = 1:v7
            let v14 = v0[v13]
                if !isequal(v14,Inf)
                    for v15 = 1:v7
                        v4[v15] <<min>>= (v14 + v1[v15,v13])
                    end
                end
            end
        end
        for v16 = 1:v7
            v0[v16] <<min>>= v4[v16]
        end
        v6 .= false
        for v17 = 1:v7
            v6[] |= !isequal(v0[v17],v2[v17])
        end
        v5 .= false
        v5[] := v6[]
        return v2,v3,v5,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), #changed#13414 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13424_alt#13482, ##active#13424_in_dense#13484, #D_prev#13423, #active#13424, #changed#13414, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b1cc97b03242422fa10fac0e9dd748f1(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: ###active#13424_alt#13482_size#13488 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13424_size#13487 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_est#13489 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13424_use_dense#13486 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13424_alt#13482, ##active#13424_use_dense#13486, #D_prev#13423, #active#13424, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3ce6da1c303a4c64a0e51bd95810154c(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := min(v0[],v1[])
        v8[] := (v7[] > (0.04 * v1[]))
        return v2,v8,v3,v4,v5,v6
    end
end)

# block kernel 68
# arguments: #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13424_nnz_count#13485 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13424_nnz_count#13485_local#16113 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13424_alt#13482, #D_prev#13423, #active#13424, D, G, ##active#13424_nnz_count#13485
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
    Finch.@finch_kernel function kernel_f535ded8323049368c37e867c4a40a8d(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= 0
        for v13 = 1:v7
            let v14 = v1[v13]
                let v15 = v0[v13]
                    v4[v13] := !isequal(v15,v14)
                    v6[] += !isequal(!isequal(v15,v14),false)
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v0,v4,v1,v3,v5
    end
end)

# block kernel 69
# arguments: ##active#13424_stored#13490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13424_size#13491 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_use_dense#13486 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13424_to_sparse#13492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13424_alt#13482, ##active#13424_to_sparse#13492, ##active#13424_use_dense#13486, #D_prev#13423, #active#13424, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3b6e4b20740b495d99fddf6ace6feaf1(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := (v0[] > (0.04 * v1[]))
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v7[])
        return v2,v8,v7,v3,v4,v5,v6
    end
end)

# block kernel 70
# arguments: #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), ##active#13424_use_dense#13486 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#13424_alt#13482, ##active#13424_use_dense#13486, #D_prev#13423, #active#13424, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_419d75155ded490b913cb7e9622da343(v0,v1,v2,v3,v4,v5,v6)
        v5 .= false
        for v12 = 1:v6
            let v13 = v0[v12]
                if !isequal(v13,false)
                    v5[v12] <<Finch.initwrite(false)>>= v13
                end
            end
        end
        return v5,v1,v2,v0,v3,v4
    end
end)

# block kernel 71
# arguments: #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13424_use_dense#13486 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False)))
# produces: ##active#13424_alt#13482, ##active#13424_use_dense#13486, #D_prev#13423, #active#13424, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = 1
    Finch.@finch_kernel function kernel_7a1b163f7c3749f7a2c4a7e7250c787a(v0,v1,v2,v3,v4,v5,v6)
        v5 .= false
        for v12 = 1:v6
            let v13 = v1[v12]
                let v14 = v0[v12]
                    if !isequal(!isequal(v14,v13),false)
                        v5[v12] <<Finch.initwrite(false)>>= !isequal(v14,v13)
                    end
                end
            end
        end
        return v5,v2,v0,v3,v1,v4
    end
end)

# block kernel 72
# arguments: ##active#13424_use_dense#13486 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13424_alt#13482, ##active#13424_in_dense#13484, ##active#13424_use_dense#13486, #D_prev#13423, #active#13424, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_183bea38d4dc4015ab48404669b09b25(v0,v1,v2,v3,v4,v5,v6)
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v0[]
        return v1,v6,v0,v2,v3,v4,v5
    end
end)

# block kernel 73
# arguments: #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13424_alt#13482, ##active#13424_in_dense#13484, #D_prev#13423, #active#13424, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_4a2206f72de946f283a79d9125698f47(v0,v1,v2,v3,v4,v5,v6,v7,v11)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v1[v14]
                let v16 = v0[v14]
                    if v16
                        v2[v14] := v15
                    end
                    if !isequal(v16,false)
                        if !isequal(v15,Inf)
                            for v17 = 1:v11
                                v6[v17] <<min>>= (ifelse(v16,0,Inf) + v15 + v3[v17,v14])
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
# arguments: ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13424_alt#13482, ##active#13424_in_dense#13484, #D_prev#13423, #active#13424, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_afdd7621778f45c4a7c0ff3bc23f40e4(v0,v1,v2,v3,v4,v5,v6,v7,v11)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v1[v14]
                let v16 = v0[v14]
                    if v16
                        v2[v14] := v15
                    end
                    if !isequal(v16,false)
                        if !isequal(v15,Inf)
                            for v17 = 1:v11
                                v6[v17] <<min>>= (ifelse(v16,0,Inf) + v15 + v3[v17,v14])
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13423 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13424_alt#13482 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=False))), ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13424 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=False))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13414 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13414_local#16271 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#13424_alt#13482, ##active#13424_in_dense#13484, #D_prev#13423, #active#13424, #changed#13414, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Bool[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
    Finch.@finch_kernel function kernel_b77d849e2c094770803e2a1af02ddfc2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        for v16 = 1:v9
            v0[v16] <<min>>= v1[v16]
        end
        v8 .= false
        for v17 = 1:v9
            v8[] |= !isequal(v0[v17],v2[v17])
        end
        v7 .= false
        v7[] := v8[]
        return v3,v4,v2,v5,v7,v0,v6
    end
end)

# block kernel 76
# arguments: ##active#13424_in_dense#13484 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13424_in_alt#13493 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13424_in_alt#13493, D
# reuses kernel_4f82738b478a4b93a8752c9caf233cca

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
glam_alloc_8(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, Vector{Bool}(undef, d1)), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1)))
glam_alloc_9(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_9 = glam_pool(typeof(glam_alloc_9(1)))
glam_alloc_10(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_10 = glam_pool(typeof(glam_alloc_10(1, 1)))

function sssp(G, source)
    local nG0, D, _ok_13406, _condition_13407, __ok_13406_local_13509, _delta_13378, _start_13379, __start_13379_local_13524, _init_arg_13381, _D_bucket_13380, _ok_13388, _condition_13405, __delta_13378_local_13547, __ok_13388_local_13550, _bucket_13389, _remaining_13390, _condition_13395, _init_arg_13425, _active_13418, __active_13418_nnz_count_13438, _init_arg_13436, __active_13418_alt_13435, _lo_13391, _hi_13392, _changed_13408, _D_prev_13409, _D_reached_13393, __active_13418_in_dense_13437, __lo_13391_local_13675, __hi_13392_local_13678, __changed_13408_local_13681, __D_bucket_13380_prev_13417, __lo_13391_local_13754, __hi_13392_local_13757, __active_13418_size_13440, ___active_13418_alt_13435_size_13441, __active_13418_est_13442, __active_13418_use_dense_13439, ___active_13418_nnz_count_13438_local_13858, __active_13418_stored_13443, __active_13418_size_13444, __active_13418_to_sparse_13445, __changed_13408_local_14125, __active_13418_in_alt_13446, ___active_13418_nnz_count_13438_local_14150, __bucket_13389_local_13708, __start_13379_local_13711, __delta_13378_local_13714, __remaining_13390_local_13717, _G_L_13382, _G_H_13385, _bucket_13396, _remaining_13397, _condition_13404, __delta_13378_local_13605, _lo_13398, _hi_13399, _changed_13411, _D_prev_13412, __lo_13398_local_14208, __hi_13399_local_14211, _init_arg_13429, __D_bucket_13380_prev_13419, _active_13420, __active_13420_nnz_count_13450, _D_reached_13400, __changed_13411_local_14289, _init_arg_13448, __active_13420_alt_13447, __active_13420_in_dense_13449, __lo_13398_local_14367, __hi_13399_local_14370, __active_13420_size_13452, ___active_13420_alt_13447_size_13453, __active_13420_est_13454, __active_13420_use_dense_13451, ___active_13420_nnz_count_13450_local_14480, __active_13420_stored_13455, __active_13420_size_13456, __active_13420_to_sparse_13457, __changed_13411_local_14778, __active_13420_in_alt_13458, _init_arg_13431, __D_bucket_13380_prev_13421, _active_13422, __active_13422_nnz_count_13473, _D_reached_heavy_13402, __bucket_13396_local_14846, __start_13379_local_14849, __delta_13378_local_14852, __remaining_13397_local_14855, _init_arg_13471, __active_13422_alt_13470, __active_13422_in_dense_13472, _init_arg_13460, __active_13420_alt_13459, __active_13420_in_dense_13461, __lo_13398_local_15001, __hi_13399_local_15004, __changed_13411_local_15007, __lo_13398_local_15057, __hi_13399_local_15060, __active_13420_size_13463, ___active_13420_alt_13459_size_13464, __active_13420_est_13465, __active_13420_use_dense_13462, ___active_13420_nnz_count_13450_local_15203, __active_13420_stored_13466, __active_13420_size_13467, __active_13420_to_sparse_13468, __changed_13411_local_15564, __active_13420_in_alt_13469, ___active_13420_nnz_count_13450_local_15605, __active_13422_size_13475, ___active_13422_alt_13470_size_13476, __active_13422_est_13477, __active_13422_use_dense_13474, ___active_13422_nnz_count_13473_local_15689, __active_13422_stored_13478, __active_13422_size_13479, __active_13422_to_sparse_13480, __bucket_13396_local_15982, __start_13379_local_15985, __delta_13378_local_15988, __remaining_13397_local_15991, __active_13422_in_alt_13481, _init_arg_13416, _changed_13414, _D_prev_13423, _active_13424, __active_13424_nnz_count_13485, D_new, __changed_13414_local_16040, _init_arg_13483, __active_13424_alt_13482, __active_13424_in_dense_13484, __active_13424_size_13487, ___active_13424_alt_13482_size_13488, __active_13424_est_13489, __active_13424_use_dense_13486, ___active_13424_nnz_count_13485_local_16113, __active_13424_stored_13490, __active_13424_size_13491, __active_13424_to_sparse_13492, __changed_13414_local_16271, __active_13424_in_alt_13493
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13406 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13407 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_13406_local_13509 = Finch.Scalar{true, Bool}(true)
    (_condition_13407, D, G, ) = kernel_00cd6f9c247f4ebc9e86897c0fb84bde(D, source, G, _ok_13406, _condition_13407, __ok_13406_local_13509, finch_size(G, 0), finch_size(G, 1))
    __ok_13406_local_13509 = glam_release!(__ok_13406_local_13509, glam_args)
    _ok_13406 = glam_release!(_ok_13406, glam_args)
    if _condition_13407[]
        _condition_13407 = glam_release!(_condition_13407, glam_args)
        _delta_13378 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13379 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_13379_local_13524 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_13378, _start_13379, D, G, ) = kernel_4604a7432ab7465fb0395d8484daab52(D, G, _delta_13378, _start_13379, __start_13379_local_13524, finch_size(D, 0))
        __start_13379_local_13524 = glam_release!(__start_13379_local_13524, glam_args)
        _init_arg_13381 = glam_size(D, 0)
        _D_bucket_13380 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13381[]))), Int(_init_arg_13381[])))
        _init_arg_13381 = glam_release!(_init_arg_13381, glam_args)
        _ok_13388 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13405 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_13378_local_13547 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_13388_local_13550 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_13380, _condition_13405, _delta_13378, _start_13379, D, G, ) = kernel_82be7e824c9c43f0bc8e2d29311050ce(G, _delta_13378, _D_bucket_13380, _start_13379, D, _ok_13388, _condition_13405, __delta_13378_local_13547, __ok_13388_local_13550, finch_size(G, 0), finch_size(G, 1))
        __delta_13378_local_13547 = glam_release!(__delta_13378_local_13547, glam_args)
        __ok_13388_local_13550 = glam_release!(__ok_13388_local_13550, glam_args)
        _ok_13388 = glam_release!(_ok_13388, glam_args)
        if _condition_13405[]
            _condition_13405 = glam_release!(_condition_13405, glam_args)
            _bucket_13389 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13390 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13395 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13380, _bucket_13389, _condition_13395, _delta_13378, _start_13379, D, G, ) = kernel_e7a901cb197d46a6808dcc4292d252f3(_D_bucket_13380, _delta_13378, _start_13379, D, G, _bucket_13389, _remaining_13390, _condition_13395)
            _remaining_13390 = glam_release!(_remaining_13390, glam_args)
            _init_arg_13425 = glam_size(_D_bucket_13380, 0)
            _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
            _active_13418 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13425[]))), Int(_init_arg_13425[])))
            _init_arg_13425 = glam_release!(_init_arg_13425, glam_args)
            __active_13418_nnz_count_13438 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13418_nnz_count_13438 = glam_release!(__active_13418_nnz_count_13438, glam_args)
            _init_arg_13436 = glam_size(_active_13418, 0)
            __active_13418_alt_13435 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13436[]))), Int(_init_arg_13436[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13436[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13436 = glam_release!(_init_arg_13436, glam_args)
            while _condition_13395[]
                _condition_13395 = glam_release!(_condition_13395, glam_args)
                _lo_13391 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13392 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13408 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13418_alt_13435, _active_13418, _bucket_13389, _changed_13408, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_5551e2beb27a4a428a741119b2b491e5(_start_13379, _bucket_13389, _delta_13378, __active_13418_alt_13435, _active_13418, D, G, _lo_13391, _hi_13392, _changed_13408)
                while _changed_13408[]
                    _changed_13408 = glam_release!(_changed_13408, glam_args)
                    _D_prev_13409 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13408 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13418_in_dense_13437 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13391_local_13675 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13392_local_13678 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13408_local_13681 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, _active_13418, _bucket_13389, _changed_13408, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_25e61378f9d542aeadba01a2b5f7aa8f(D, _lo_13391, _hi_13392, G, __active_13418_alt_13435, _active_13418, _bucket_13389, _delta_13378, _start_13379, _D_prev_13409, _D_bucket_13380, _D_reached_13393, _changed_13408, __active_13418_in_dense_13437, __lo_13391_local_13675, __hi_13392_local_13678, __changed_13408_local_13681, finch_size(D, 0))
                    __changed_13408_local_13681 = glam_release!(__changed_13408_local_13681, glam_args)
                    __hi_13392_local_13678 = glam_release!(__hi_13392_local_13678, glam_args)
                    __lo_13391_local_13675 = glam_release!(__lo_13391_local_13675, glam_args)
                    _D_prev_13409 = glam_release!(_D_prev_13409, glam_args)
                    _D_reached_13393 = glam_release!(_D_reached_13393, glam_args)
                    while _changed_13408[]
                        _changed_13408 = glam_release!(_changed_13408, glam_args)
                        _D_prev_13409 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13391_local_13754 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13392_local_13757 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13380_prev_13417, __active_13418_alt_13435, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_ac87844d9dec40a6bdcf5b107bf9d18b(D, _lo_13391, _hi_13392, __D_bucket_13380_prev_13417, __active_13418_alt_13435, _active_13418, _bucket_13389, _delta_13378, _start_13379, G, _D_prev_13409, _D_bucket_13380, __lo_13391_local_13754, __hi_13392_local_13757, finch_size(D, 0))
                        __active_13418_in_dense_13437 = glam_release!(__active_13418_in_dense_13437, glam_args)
                        __hi_13392_local_13757 = glam_release!(__hi_13392_local_13757, glam_args)
                        __lo_13391_local_13754 = glam_release!(__lo_13391_local_13754, glam_args)
                        __active_13418_size_13440 = glam_size(_active_13418, 0)
                        ___active_13418_alt_13435_size_13441 = glam_size(__active_13418_alt_13435, 0)
                        __active_13418_est_13442 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_13418_use_dense_13439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_2eb59f679c5a4156a1475f76e6ce2687(___active_13418_alt_13435_size_13441, __active_13418_size_13440, __D_bucket_13380_prev_13417, __active_13418_alt_13435, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_est_13442, __active_13418_use_dense_13439)
                        ___active_13418_alt_13435_size_13441 = glam_release!(___active_13418_alt_13435_size_13441, glam_args)
                        __active_13418_est_13442 = glam_release!(__active_13418_est_13442, glam_args)
                        __active_13418_size_13440 = glam_release!(__active_13418_size_13440, glam_args)
                        if __active_13418_use_dense_13439[]
                            _active_13418 = glam_release!(_active_13418, glam_args)
                            _active_13418 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13380_prev_13417, 0), ))
                            __active_13418_nnz_count_13438 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13418_nnz_count_13438_local_13858 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13380_prev_13417, __active_13418_alt_13435, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_nnz_count_13438, ) = kernel_e80833c3e88d4a7ab95ebe5971f85ef5(__D_bucket_13380_prev_13417, _D_bucket_13380, __active_13418_alt_13435, _D_prev_13409, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, _active_13418, __active_13418_nnz_count_13438, ___active_13418_nnz_count_13438_local_13858, finch_size(__D_bucket_13380_prev_13417, 0))
                            ___active_13418_nnz_count_13438_local_13858 = glam_release!(___active_13418_nnz_count_13438_local_13858, glam_args)
                            __active_13418_use_dense_13439 = glam_release!(__active_13418_use_dense_13439, glam_args)
                            __active_13418_stored_13443 = glam_nnz(_active_13418, __active_13418_nnz_count_13438, 0)
                            __active_13418_nnz_count_13438 = glam_release!(__active_13418_nnz_count_13438, glam_args)
                            __active_13418_size_13444 = glam_size(_active_13418, 0)
                            __active_13418_use_dense_13439 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13418_to_sparse_13445 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_to_sparse_13445, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_8fc1f7fdd5784203b71bad2a184f9430(__active_13418_stored_13443, __active_13418_size_13444, __D_bucket_13380_prev_13417, __active_13418_alt_13435, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_use_dense_13439, __active_13418_to_sparse_13445)
                            __active_13418_size_13444 = glam_release!(__active_13418_size_13444, glam_args)
                            __active_13418_stored_13443 = glam_release!(__active_13418_stored_13443, glam_args)
                            if __active_13418_to_sparse_13445[]
                                __active_13418_to_sparse_13445 = glam_release!(__active_13418_to_sparse_13445, glam_args)
                                __active_13418_alt_13435 = glam_release!(__active_13418_alt_13435, glam_args)
                                __active_13418_alt_13435 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_13418, 0), ))
                                (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_a03cb36753da456d8125b1fc4444c4fb(_active_13418, __D_bucket_13380_prev_13417, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_alt_13435, finch_size(_active_13418, 0))
                            else
                                __active_13418_to_sparse_13445 = glam_release!(__active_13418_to_sparse_13445, glam_args)
                            end
                        else
                            __active_13418_alt_13435 = glam_release!(__active_13418_alt_13435, glam_args)
                            __active_13418_alt_13435 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_13380_prev_13417, 0), ))
                            (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_0c3834876147448f951f18fa8c8183a7(__D_bucket_13380_prev_13417, _D_bucket_13380, __active_13418_use_dense_13439, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_alt_13435, finch_size(__D_bucket_13380_prev_13417, 0))
                        end
                        __active_13418_in_dense_13437 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, __active_13418_use_dense_13439, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_268a8bbe027141359f9f30e94118c4b9(__active_13418_use_dense_13439, __D_bucket_13380_prev_13417, __active_13418_alt_13435, _D_bucket_13380, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, __active_13418_in_dense_13437)
                        if __active_13418_use_dense_13439[]
                            __active_13418_use_dense_13439 = glam_release!(__active_13418_use_dense_13439, glam_args)
                            _D_reached_13393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, _D_prev_13409, _D_reached_13393, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_dcc9fb17a9b44b4ca1ac19a552c34211(_active_13418, _D_bucket_13380, __D_bucket_13380_prev_13417, G, __active_13418_alt_13435, __active_13418_in_dense_13437, _D_prev_13409, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, _D_reached_13393, finch_size(_active_13418, 0), finch_size(G, 1))
                            _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                        else
                            __active_13418_use_dense_13439 = glam_release!(__active_13418_use_dense_13439, glam_args)
                            _D_reached_13393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, _D_prev_13409, _D_reached_13393, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_be6686009606431084c30f034e9249a2(__active_13418_alt_13435, _D_bucket_13380, __D_bucket_13380_prev_13417, G, __active_13418_in_dense_13437, _D_prev_13409, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, _D_reached_13393, finch_size(__active_13418_alt_13435, 0), finch_size(G, 1))
                            _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                        end
                        _changed_13408 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13408_local_14125 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, _active_13418, _bucket_13389, _changed_13408, _delta_13378, _hi_13392, _lo_13391, _start_13379, D, G, ) = kernel_682aeaf0bde7407f9484fc219d3c9424(D, _D_reached_13393, _D_prev_13409, __D_bucket_13380_prev_13417, __active_13418_alt_13435, __active_13418_in_dense_13437, _active_13418, _bucket_13389, _delta_13378, _hi_13392, _lo_13391, _start_13379, G, _changed_13408, __changed_13408_local_14125, finch_size(D, 0))
                        __changed_13408_local_14125 = glam_release!(__changed_13408_local_14125, glam_args)
                        _D_prev_13409 = glam_release!(_D_prev_13409, glam_args)
                        _D_reached_13393 = glam_release!(_D_reached_13393, glam_args)
                    end
                    _changed_13408 = glam_release!(_changed_13408, glam_args)
                    __active_13418_in_alt_13446 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13418_alt_13435, __active_13418_in_alt_13446, _active_13418, _bucket_13389, _delta_13378, _start_13379, D, G, ) = kernel_7239baa993dd4a2b9cc110d6943fac76(__active_13418_in_dense_13437, __active_13418_alt_13435, _active_13418, _bucket_13389, _delta_13378, _start_13379, D, G, __active_13418_in_alt_13446)
                    __D_bucket_13380_prev_13417 = glam_release!(__D_bucket_13380_prev_13417, glam_args)
                    __active_13418_in_dense_13437 = glam_release!(__active_13418_in_dense_13437, glam_args)
                    _hi_13392 = glam_release!(_hi_13392, glam_args)
                    _lo_13391 = glam_release!(_lo_13391, glam_args)
                    if __active_13418_in_alt_13446[]
                        __active_13418_in_alt_13446 = glam_release!(__active_13418_in_alt_13446, glam_args)
                        _active_13418 = glam_release!(_active_13418, glam_args)
                        _active_13418 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__active_13418_alt_13435, 0), ))
                        __active_13418_nnz_count_13438 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13418_nnz_count_13438_local_14150 = Finch.Scalar{0, Int64}(0)
                        (__active_13418_alt_13435, _active_13418, _bucket_13389, _delta_13378, _start_13379, D, G, __active_13418_nnz_count_13438, ) = kernel_d6da9ce158bb4fa1bb8b9e34eae504d1(__active_13418_alt_13435, _bucket_13389, _delta_13378, _start_13379, D, G, _active_13418, __active_13418_nnz_count_13438, ___active_13418_nnz_count_13438_local_14150, finch_size(__active_13418_alt_13435, 0))
                        ___active_13418_nnz_count_13438_local_14150 = glam_release!(___active_13418_nnz_count_13438_local_14150, glam_args)
                        __active_13418_nnz_count_13438 = glam_release!(__active_13418_nnz_count_13438, glam_args)
                    else
                        __active_13418_in_alt_13446 = glam_release!(__active_13418_in_alt_13446, glam_args)
                    end
                    break
                end
                _changed_13408 = glam_release!(_changed_13408, glam_args)
                _remaining_13390 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13395 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13389_local_13708 = Finch.Scalar{0, Int64}(0)
                __start_13379_local_13711 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13378_local_13714 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13390_local_13717 = Finch.Scalar{0, Int64}(0)
                (__active_13418_alt_13435, _active_13418, _bucket_13389, _condition_13395, _delta_13378, _start_13379, D, G, ) = kernel_722813bb425a43799226b45838525205(_bucket_13389, D, _start_13379, _delta_13378, __active_13418_alt_13435, _active_13418, G, _remaining_13390, _condition_13395, __bucket_13389_local_13708, __start_13379_local_13711, __delta_13378_local_13714, __remaining_13390_local_13717, finch_size(D, 0))
                __bucket_13389_local_13708 = glam_release!(__bucket_13389_local_13708, glam_args)
                __delta_13378_local_13714 = glam_release!(__delta_13378_local_13714, glam_args)
                __remaining_13390_local_13717 = glam_release!(__remaining_13390_local_13717, glam_args)
                __start_13379_local_13711 = glam_release!(__start_13379_local_13711, glam_args)
                _hi_13392 = glam_release!(_hi_13392, glam_args)
                _lo_13391 = glam_release!(_lo_13391, glam_args)
                _remaining_13390 = glam_release!(_remaining_13390, glam_args)
            end
            _condition_13395 = glam_release!(_condition_13395, glam_args)
            __active_13418_alt_13435 = glam_release!(__active_13418_alt_13435, glam_args)
            _active_13418 = glam_release!(_active_13418, glam_args)
            _bucket_13389 = glam_release!(_bucket_13389, glam_args)
            _delta_13378 = glam_release!(_delta_13378, glam_args)
            _start_13379 = glam_release!(_start_13379, glam_args)
        else
            _condition_13405 = glam_release!(_condition_13405, glam_args)
            _G_L_13382 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13385 = glam_acquire(glam_alloc_10, GLAM_POOL_10, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13396 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13397 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13404 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_13378_local_13605 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _condition_13404, _delta_13378, _start_13379, D, ) = kernel_b14b5361396d454ba1f6f0ac44a56795(_delta_13378, G, _D_bucket_13380, _start_13379, D, _G_L_13382, _G_H_13385, _bucket_13396, _remaining_13397, _condition_13404, __delta_13378_local_13605, finch_size(G, 0), finch_size(G, 1))
            __delta_13378_local_13605 = glam_release!(__delta_13378_local_13605, glam_args)
            _remaining_13397 = glam_release!(_remaining_13397, glam_args)
            while _condition_13404[]
                _condition_13404 = glam_release!(_condition_13404, glam_args)
                _lo_13398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_c227b93da667450dac2e39d5a93af491(_start_13379, _bucket_13396, _delta_13378, _D_bucket_13380, _G_H_13385, _G_L_13382, D, _lo_13398, _hi_13399, _changed_13411)
                while _changed_13411[]
                    _changed_13411 = glam_release!(_changed_13411, glam_args)
                    _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                    _D_prev_13412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __lo_13398_local_14208 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13399_local_14211 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_cc840c36944147f79e48306272135a15(D, _lo_13398, _hi_13399, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _start_13379, _D_prev_13412, _D_bucket_13380, __lo_13398_local_14208, __hi_13399_local_14211, finch_size(D, 0))
                    __hi_13399_local_14211 = glam_release!(__hi_13399_local_14211, glam_args)
                    __lo_13398_local_14208 = glam_release!(__lo_13398_local_14208, glam_args)
                    _init_arg_13429 = glam_size(_D_bucket_13380, 0)
                    __D_bucket_13380_prev_13419 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13380, 0), ))
                    (__D_bucket_13380_prev_13419, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _hi_13399, _init_arg_13429, _lo_13398, _start_13379, D, ) = kernel_ac31c7c7138946f99f3117caba5be8c3(_D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _hi_13399, _init_arg_13429, _lo_13398, _start_13379, D, __D_bucket_13380_prev_13419, finch_size(_D_bucket_13380, 0))
                    _active_13420 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13429[]))), Int(_init_arg_13429[])))
                    _init_arg_13429 = glam_release!(_init_arg_13429, glam_args)
                    __active_13420_nnz_count_13450 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_13420_nnz_count_13450 = glam_release!(__active_13420_nnz_count_13450, glam_args)
                    _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13382, 1), ))
                    _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __changed_13411_local_14289 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13380_prev_13419, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_ce6038bd559f4672a5103db5788305fa(_D_bucket_13380, _G_L_13382, D, _D_prev_13412, __D_bucket_13380_prev_13419, _G_H_13385, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, _D_reached_13400, _changed_13411, __changed_13411_local_14289, finch_size(_D_bucket_13380, 0), finch_size(_G_L_13382, 1))
                    __changed_13411_local_14289 = glam_release!(__changed_13411_local_14289, glam_args)
                    _D_prev_13412 = glam_release!(_D_prev_13412, glam_args)
                    _D_reached_13400 = glam_release!(_D_reached_13400, glam_args)
                    _init_arg_13448 = glam_size(_active_13420, 0)
                    __active_13420_alt_13447 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13448[]))), Int(_init_arg_13448[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13448[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13448 = glam_release!(_init_arg_13448, glam_args)
                    __active_13420_in_dense_13449 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_1aec67b92601422985142f855ac1547b(__D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_in_dense_13449)
                    while _changed_13411[]
                        _changed_13411 = glam_release!(_changed_13411, glam_args)
                        _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                        _D_prev_13412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13398_local_14367 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13399_local_14370 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_0daa29e0a954426b9c9ffda1872ff29e(D, _lo_13398, _hi_13399, __D_bucket_13380_prev_13419, __active_13420_alt_13447, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _start_13379, _D_prev_13412, _D_bucket_13380, __lo_13398_local_14367, __hi_13399_local_14370, finch_size(D, 0))
                        __active_13420_in_dense_13449 = glam_release!(__active_13420_in_dense_13449, glam_args)
                        __hi_13399_local_14370 = glam_release!(__hi_13399_local_14370, glam_args)
                        __lo_13398_local_14367 = glam_release!(__lo_13398_local_14367, glam_args)
                        __active_13420_size_13452 = glam_size(_active_13420, 0)
                        ___active_13420_alt_13447_size_13453 = glam_size(__active_13420_alt_13447, 0)
                        __active_13420_est_13454 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_13420_use_dense_13451 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_b7f77d2087f04bf98189486473cf41d6(___active_13420_alt_13447_size_13453, __active_13420_size_13452, __D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_est_13454, __active_13420_use_dense_13451)
                        ___active_13420_alt_13447_size_13453 = glam_release!(___active_13420_alt_13447_size_13453, glam_args)
                        __active_13420_est_13454 = glam_release!(__active_13420_est_13454, glam_args)
                        __active_13420_size_13452 = glam_release!(__active_13420_size_13452, glam_args)
                        if __active_13420_use_dense_13451[]
                            _active_13420 = glam_release!(_active_13420, glam_args)
                            _active_13420 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13380_prev_13419, 0), ))
                            __active_13420_nnz_count_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13420_nnz_count_13450_local_14480 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_nnz_count_13450, ) = kernel_26725746ae174ece943eb9a1385bb52b(__D_bucket_13380_prev_13419, _D_bucket_13380, __active_13420_alt_13447, _D_prev_13412, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _active_13420, __active_13420_nnz_count_13450, ___active_13420_nnz_count_13450_local_14480, finch_size(__D_bucket_13380_prev_13419, 0))
                            ___active_13420_nnz_count_13450_local_14480 = glam_release!(___active_13420_nnz_count_13450_local_14480, glam_args)
                            __active_13420_use_dense_13451 = glam_release!(__active_13420_use_dense_13451, glam_args)
                            __active_13420_stored_13455 = glam_nnz(_active_13420, __active_13420_nnz_count_13450, 0)
                            __active_13420_nnz_count_13450 = glam_release!(__active_13420_nnz_count_13450, glam_args)
                            __active_13420_size_13456 = glam_size(_active_13420, 0)
                            __active_13420_use_dense_13451 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13420_to_sparse_13457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_to_sparse_13457, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_109d807c1fbf47c99c5caaac0f025bed(__active_13420_stored_13455, __active_13420_size_13456, __D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_use_dense_13451, __active_13420_to_sparse_13457)
                            __active_13420_size_13456 = glam_release!(__active_13420_size_13456, glam_args)
                            __active_13420_stored_13455 = glam_release!(__active_13420_stored_13455, glam_args)
                            if __active_13420_to_sparse_13457[]
                                __active_13420_to_sparse_13457 = glam_release!(__active_13420_to_sparse_13457, glam_args)
                                __active_13420_alt_13447 = glam_release!(__active_13420_alt_13447, glam_args)
                                __active_13420_alt_13447 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_13420, 0), ))
                                (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_aae5d27b28e848c0b1af12fe0b215406(_active_13420, __D_bucket_13380_prev_13419, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_alt_13447, finch_size(_active_13420, 0))
                            else
                                __active_13420_to_sparse_13457 = glam_release!(__active_13420_to_sparse_13457, glam_args)
                            end
                        else
                            __active_13420_alt_13447 = glam_release!(__active_13420_alt_13447, glam_args)
                            __active_13420_alt_13447 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_13380_prev_13419, 0), ))
                            (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_3e3f182997cf459d803ec7f167515c90(__D_bucket_13380_prev_13419, _D_bucket_13380, __active_13420_use_dense_13451, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_alt_13447, finch_size(__D_bucket_13380_prev_13419, 0))
                        end
                        __active_13420_in_dense_13449 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, __active_13420_use_dense_13451, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_2086718e5b7a49ab9761492f7bf02af5(__active_13420_use_dense_13451, __D_bucket_13380_prev_13419, __active_13420_alt_13447, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_in_dense_13449)
                        if __active_13420_use_dense_13451[]
                            __active_13420_use_dense_13451 = glam_release!(__active_13420_use_dense_13451, glam_args)
                            _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13382, 1), ))
                            (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_bucket_13380, _D_prev_13412, _D_reached_13400, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_57943568ef1e4152ad97a61f95ef5517(_active_13420, _D_bucket_13380, __D_bucket_13380_prev_13419, _G_L_13382, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_prev_13412, _G_H_13385, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _D_reached_13400, finch_size(_active_13420, 0), finch_size(_G_L_13382, 1))
                        else
                            __active_13420_use_dense_13451 = glam_release!(__active_13420_use_dense_13451, glam_args)
                            _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13382, 1), ))
                            (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_bucket_13380, _D_prev_13412, _D_reached_13400, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_2e0f0f0198e84af99b05666f65af01ca(__active_13420_alt_13447, _D_bucket_13380, __D_bucket_13380_prev_13419, _G_L_13382, __active_13420_in_dense_13449, _D_prev_13412, _G_H_13385, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _D_reached_13400, finch_size(__active_13420_alt_13447, 0), finch_size(_G_L_13382, 1))
                        end
                        _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13411_local_14778 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_7b7110cb6ae94bffb24d053a7f3c8492(D, _D_reached_13400, _D_prev_13412, __D_bucket_13380_prev_13419, __active_13420_alt_13447, __active_13420_in_dense_13449, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, _changed_13411, __changed_13411_local_14778, finch_size(D, 0))
                        __changed_13411_local_14778 = glam_release!(__changed_13411_local_14778, glam_args)
                        _D_prev_13412 = glam_release!(_D_prev_13412, glam_args)
                        _D_reached_13400 = glam_release!(_D_reached_13400, glam_args)
                    end
                    _changed_13411 = glam_release!(_changed_13411, glam_args)
                    __active_13420_in_alt_13458 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13420_in_alt_13458, _D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_19b37f030f214e27ad2ac2639cc918a1(__active_13420_in_dense_13449, _D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _start_13379, D, __active_13420_in_alt_13458)
                    __D_bucket_13380_prev_13419 = glam_release!(__D_bucket_13380_prev_13419, glam_args)
                    __active_13420_alt_13447 = glam_release!(__active_13420_alt_13447, glam_args)
                    __active_13420_in_dense_13449 = glam_release!(__active_13420_in_dense_13449, glam_args)
                    _active_13420 = glam_release!(_active_13420, glam_args)
                    _hi_13399 = glam_release!(_hi_13399, glam_args)
                    _lo_13398 = glam_release!(_lo_13398, glam_args)
                    if __active_13420_in_alt_13458[]
                        __active_13420_in_alt_13458 = glam_release!(__active_13420_in_alt_13458, glam_args)
                    else
                        __active_13420_in_alt_13458 = glam_release!(__active_13420_in_alt_13458, glam_args)
                    end
                    break
                end
                _changed_13411 = glam_release!(_changed_13411, glam_args)
                _init_arg_13431 = glam_size(_D_bucket_13380, 0)
                _hi_13399 = glam_release!(_hi_13399, glam_args)
                _lo_13398 = glam_release!(_lo_13398, glam_args)
                __D_bucket_13380_prev_13421 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13380, 0), ))
                (__D_bucket_13380_prev_13421, _D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _init_arg_13431, _start_13379, D, ) = kernel_9a4c52aec489433fa8a71167c6994f3f(_D_bucket_13380, _G_H_13385, _G_L_13382, _bucket_13396, _delta_13378, _init_arg_13431, _start_13379, D, __D_bucket_13380_prev_13421, finch_size(_D_bucket_13380, 0))
                _active_13422 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13431[]))), Int(_init_arg_13431[])))
                __active_13422_nnz_count_13473 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13422_nnz_count_13473 = glam_release!(__active_13422_nnz_count_13473, glam_args)
                _D_reached_heavy_13402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13385, 1), ))
                _remaining_13397 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13404 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13396_local_14846 = Finch.Scalar{0, Int64}(0)
                __start_13379_local_14849 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13378_local_14852 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13397_local_14855 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_13380_prev_13421, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13422, _bucket_13396, _condition_13404, _delta_13378, _init_arg_13431, _start_13379, D, ) = kernel_a2cc48b7ffa7451f99c54d4398d31ab8(_D_bucket_13380, _G_H_13385, D, _bucket_13396, _start_13379, _delta_13378, __D_bucket_13380_prev_13421, _G_L_13382, _active_13422, _init_arg_13431, _D_reached_heavy_13402, _remaining_13397, _condition_13404, __bucket_13396_local_14846, __start_13379_local_14849, __delta_13378_local_14852, __remaining_13397_local_14855, finch_size(_D_bucket_13380, 0), finch_size(_G_H_13385, 1))
                __bucket_13396_local_14846 = glam_release!(__bucket_13396_local_14846, glam_args)
                __delta_13378_local_14852 = glam_release!(__delta_13378_local_14852, glam_args)
                __remaining_13397_local_14855 = glam_release!(__remaining_13397_local_14855, glam_args)
                __start_13379_local_14849 = glam_release!(__start_13379_local_14849, glam_args)
                _D_reached_heavy_13402 = glam_release!(_D_reached_heavy_13402, glam_args)
                _remaining_13397 = glam_release!(_remaining_13397, glam_args)
                _active_13420 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13431[]))), Int(_init_arg_13431[])))
                _init_arg_13431 = glam_release!(_init_arg_13431, glam_args)
                __active_13420_nnz_count_13450 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13420_nnz_count_13450 = glam_release!(__active_13420_nnz_count_13450, glam_args)
                _init_arg_13471 = glam_size(_active_13422, 0)
                __active_13422_alt_13470 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13471[]))), Int(_init_arg_13471[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13471[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13471 = glam_release!(_init_arg_13471, glam_args)
                __active_13422_in_dense_13472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_13380_prev_13421, __active_13422_alt_13470, __active_13422_in_dense_13472, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _condition_13404, _delta_13378, _start_13379, D, ) = kernel_35f8e2be14ef460186d34532f373e247(__D_bucket_13380_prev_13421, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _condition_13404, _delta_13378, _start_13379, D, __active_13422_in_dense_13472)
                _init_arg_13460 = glam_size(_active_13420, 0)
                __active_13420_alt_13459 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13460[]))), Int(_init_arg_13460[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13460[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13460 = glam_release!(_init_arg_13460, glam_args)
                while _condition_13404[]
                    _condition_13404 = glam_release!(_condition_13404, glam_args)
                    _lo_13398 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_13399 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_8120db082dc74c209968a623a121b351(_start_13379, _bucket_13396, _delta_13378, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, D, _lo_13398, _hi_13399, _changed_13411)
                    __active_13422_in_dense_13472 = glam_release!(__active_13422_in_dense_13472, glam_args)
                    while _changed_13411[]
                        _changed_13411 = glam_release!(_changed_13411, glam_args)
                        _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                        _D_prev_13412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_13380_prev_13419 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13420_in_dense_13461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_13398_local_15001 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13399_local_15004 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13411_local_15007 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_3b3513dc5a7949c28c33784771bd4616(D, _lo_13398, _hi_13399, _G_L_13382, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _G_H_13385, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, _D_prev_13412, _D_bucket_13380, __D_bucket_13380_prev_13419, _D_reached_13400, _changed_13411, __active_13420_in_dense_13461, __lo_13398_local_15001, __hi_13399_local_15004, __changed_13411_local_15007, finch_size(D, 0))
                        __changed_13411_local_15007 = glam_release!(__changed_13411_local_15007, glam_args)
                        __hi_13399_local_15004 = glam_release!(__hi_13399_local_15004, glam_args)
                        __lo_13398_local_15001 = glam_release!(__lo_13398_local_15001, glam_args)
                        _D_prev_13412 = glam_release!(_D_prev_13412, glam_args)
                        _D_reached_13400 = glam_release!(_D_reached_13400, glam_args)
                        while _changed_13411[]
                            _changed_13411 = glam_release!(_changed_13411, glam_args)
                            _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                            _D_prev_13412 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_13380 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            __lo_13398_local_15057 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_13399_local_15060 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_0fa47cbf54514a0fb9714b9e218787c7(D, _lo_13398, _hi_13399, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, _D_prev_13412, _D_bucket_13380, __lo_13398_local_15057, __hi_13399_local_15060, finch_size(D, 0))
                            __active_13420_in_dense_13461 = glam_release!(__active_13420_in_dense_13461, glam_args)
                            __hi_13399_local_15060 = glam_release!(__hi_13399_local_15060, glam_args)
                            __lo_13398_local_15057 = glam_release!(__lo_13398_local_15057, glam_args)
                            __active_13420_size_13463 = glam_size(_active_13420, 0)
                            ___active_13420_alt_13459_size_13464 = glam_size(__active_13420_alt_13459, 0)
                            __active_13420_est_13465 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            __active_13420_use_dense_13462 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_897f6c3eac3b4bc585c47d334f1be7bf(___active_13420_alt_13459_size_13464, __active_13420_size_13463, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_est_13465, __active_13420_use_dense_13462)
                            ___active_13420_alt_13459_size_13464 = glam_release!(___active_13420_alt_13459_size_13464, glam_args)
                            __active_13420_est_13465 = glam_release!(__active_13420_est_13465, glam_args)
                            __active_13420_size_13463 = glam_release!(__active_13420_size_13463, glam_args)
                            if __active_13420_use_dense_13462[]
                                _active_13420 = glam_release!(_active_13420, glam_args)
                                _active_13420 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13380_prev_13419, 0), ))
                                __active_13420_nnz_count_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___active_13420_nnz_count_13450_local_15203 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_nnz_count_13450, ) = kernel_02ed66adde5749db9f4b798bad2c0e25(__D_bucket_13380_prev_13419, _D_bucket_13380, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _active_13420, __active_13420_nnz_count_13450, ___active_13420_nnz_count_13450_local_15203, finch_size(__D_bucket_13380_prev_13419, 0))
                                ___active_13420_nnz_count_13450_local_15203 = glam_release!(___active_13420_nnz_count_13450_local_15203, glam_args)
                                __active_13420_use_dense_13462 = glam_release!(__active_13420_use_dense_13462, glam_args)
                                __active_13420_stored_13466 = glam_nnz(_active_13420, __active_13420_nnz_count_13450, 0)
                                __active_13420_nnz_count_13450 = glam_release!(__active_13420_nnz_count_13450, glam_args)
                                __active_13420_size_13467 = glam_size(_active_13420, 0)
                                __active_13420_use_dense_13462 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_13420_to_sparse_13468 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_to_sparse_13468, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_0cbe0238b0b54be182cc8a9f7924d317(__active_13420_stored_13466, __active_13420_size_13467, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_use_dense_13462, __active_13420_to_sparse_13468)
                                __active_13420_size_13467 = glam_release!(__active_13420_size_13467, glam_args)
                                __active_13420_stored_13466 = glam_release!(__active_13420_stored_13466, glam_args)
                                if __active_13420_to_sparse_13468[]
                                    __active_13420_to_sparse_13468 = glam_release!(__active_13420_to_sparse_13468, glam_args)
                                    __active_13420_alt_13459 = glam_release!(__active_13420_alt_13459, glam_args)
                                    __active_13420_alt_13459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_13420, 0), ))
                                    (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_912f3f1fe0a34f1a88079687096598c8(_active_13420, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_alt_13459, finch_size(_active_13420, 0))
                                else
                                    __active_13420_to_sparse_13468 = glam_release!(__active_13420_to_sparse_13468, glam_args)
                                end
                            else
                                __active_13420_alt_13459 = glam_release!(__active_13420_alt_13459, glam_args)
                                __active_13420_alt_13459 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_13380_prev_13419, 0), ))
                                (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_e63a1a8d2cbb4bfe867ff4c876e1f159(__D_bucket_13380_prev_13419, _D_bucket_13380, __D_bucket_13380_prev_13421, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_alt_13459, finch_size(__D_bucket_13380_prev_13419, 0))
                            end
                            __active_13420_in_dense_13461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13420_use_dense_13462, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_de6535f7c49a448097c60758d6fad0ff(__active_13420_use_dense_13462, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, __active_13420_in_dense_13461)
                            if __active_13420_use_dense_13462[]
                                __active_13420_use_dense_13462 = glam_release!(__active_13420_use_dense_13462, glam_args)
                                _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13382, 1), ))
                                (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _D_reached_13400, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_127939e2850c487c813c77ad542c7696(_active_13420, _D_bucket_13380, __D_bucket_13380_prev_13419, _G_L_13382, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_prev_13412, _G_H_13385, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _D_reached_13400, finch_size(_active_13420, 0), finch_size(_G_L_13382, 1))
                            else
                                __active_13420_use_dense_13462 = glam_release!(__active_13420_use_dense_13462, glam_args)
                                _D_reached_13400 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13382, 1), ))
                                (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_bucket_13380, _D_prev_13412, _D_reached_13400, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_3dddd8d337794b94ba59d4f52ddd566e(__active_13420_alt_13459, _D_bucket_13380, __D_bucket_13380_prev_13419, _G_L_13382, __D_bucket_13380_prev_13421, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_prev_13412, _G_H_13385, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, _D_reached_13400, finch_size(__active_13420_alt_13459, 0), finch_size(_G_L_13382, 1))
                            end
                            _changed_13411 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __changed_13411_local_15564 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _changed_13411, _delta_13378, _hi_13399, _lo_13398, _start_13379, D, ) = kernel_56d1ee328e5a407b89b0a4c9c8576b7e(D, _D_reached_13400, _D_prev_13412, __D_bucket_13380_prev_13419, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_dense_13461, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _hi_13399, _lo_13398, _start_13379, _changed_13411, __changed_13411_local_15564, finch_size(D, 0))
                            __changed_13411_local_15564 = glam_release!(__changed_13411_local_15564, glam_args)
                            _D_prev_13412 = glam_release!(_D_prev_13412, glam_args)
                            _D_reached_13400 = glam_release!(_D_reached_13400, glam_args)
                        end
                        _changed_13411 = glam_release!(_changed_13411, glam_args)
                        __active_13420_in_alt_13469 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13420_in_alt_13469, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_cc524d6b01bf4582b6ecdb1e61541d1e(__active_13420_in_dense_13461, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13420_in_alt_13469)
                        __D_bucket_13380_prev_13419 = glam_release!(__D_bucket_13380_prev_13419, glam_args)
                        __active_13420_in_dense_13461 = glam_release!(__active_13420_in_dense_13461, glam_args)
                        _hi_13399 = glam_release!(_hi_13399, glam_args)
                        _lo_13398 = glam_release!(_lo_13398, glam_args)
                        if __active_13420_in_alt_13469[]
                            __active_13420_in_alt_13469 = glam_release!(__active_13420_in_alt_13469, glam_args)
                            _active_13420 = glam_release!(_active_13420, glam_args)
                            _active_13420 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__active_13420_alt_13459, 0), ))
                            __active_13420_nnz_count_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13420_nnz_count_13450_local_15605 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13420_nnz_count_13450, ) = kernel_5250bca054534c18a7d9692435162186(__active_13420_alt_13459, __D_bucket_13380_prev_13421, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, _active_13420, __active_13420_nnz_count_13450, ___active_13420_nnz_count_13450_local_15605, finch_size(__active_13420_alt_13459, 0))
                            ___active_13420_nnz_count_13450_local_15605 = glam_release!(___active_13420_nnz_count_13450_local_15605, glam_args)
                            __active_13420_nnz_count_13450 = glam_release!(__active_13420_nnz_count_13450, glam_args)
                        else
                            __active_13420_in_alt_13469 = glam_release!(__active_13420_in_alt_13469, glam_args)
                        end
                        break
                    end
                    _changed_13411 = glam_release!(_changed_13411, glam_args)
                    __active_13422_size_13475 = glam_size(_active_13422, 0)
                    _hi_13399 = glam_release!(_hi_13399, glam_args)
                    _lo_13398 = glam_release!(_lo_13398, glam_args)
                    ___active_13422_alt_13470_size_13476 = glam_size(__active_13422_alt_13470, 0)
                    __active_13422_est_13477 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    __active_13422_use_dense_13474 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_9b9f2df719a6406ea9dd00a0f933775a(___active_13422_alt_13470_size_13476, __active_13422_size_13475, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_est_13477, __active_13422_use_dense_13474)
                    ___active_13422_alt_13470_size_13476 = glam_release!(___active_13422_alt_13470_size_13476, glam_args)
                    __active_13422_est_13477 = glam_release!(__active_13422_est_13477, glam_args)
                    __active_13422_size_13475 = glam_release!(__active_13422_size_13475, glam_args)
                    if __active_13422_use_dense_13474[]
                        _active_13422 = glam_release!(_active_13422, glam_args)
                        _active_13422 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(__D_bucket_13380_prev_13421, 0), ))
                        __active_13422_nnz_count_13473 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13422_nnz_count_13473_local_15689 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_nnz_count_13473, ) = kernel_011877b55dac4c1685741d1feb1caca7(__D_bucket_13380_prev_13421, _D_bucket_13380, __active_13420_alt_13459, __active_13422_alt_13470, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _start_13379, D, _active_13422, __active_13422_nnz_count_13473, ___active_13422_nnz_count_13473_local_15689, finch_size(__D_bucket_13380_prev_13421, 0))
                        ___active_13422_nnz_count_13473_local_15689 = glam_release!(___active_13422_nnz_count_13473_local_15689, glam_args)
                        __active_13422_use_dense_13474 = glam_release!(__active_13422_use_dense_13474, glam_args)
                        __active_13422_stored_13478 = glam_nnz(_active_13422, __active_13422_nnz_count_13473, 0)
                        __active_13422_nnz_count_13473 = glam_release!(__active_13422_nnz_count_13473, glam_args)
                        __active_13422_size_13479 = glam_size(_active_13422, 0)
                        __active_13422_use_dense_13474 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13422_to_sparse_13480 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_to_sparse_13480, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_1ea825ebf6984f28a4a40d54b166e609(__active_13422_stored_13478, __active_13422_size_13479, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_use_dense_13474, __active_13422_to_sparse_13480)
                        __active_13422_size_13479 = glam_release!(__active_13422_size_13479, glam_args)
                        __active_13422_stored_13478 = glam_release!(__active_13422_stored_13478, glam_args)
                        if __active_13422_to_sparse_13480[]
                            __active_13422_to_sparse_13480 = glam_release!(__active_13422_to_sparse_13480, glam_args)
                            __active_13422_alt_13470 = glam_release!(__active_13422_alt_13470, glam_args)
                            __active_13422_alt_13470 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_13422, 0), ))
                            (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_3638a94e85f644a298a75dbbe0948c38(_active_13422, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_alt_13470, finch_size(_active_13422, 0))
                        else
                            __active_13422_to_sparse_13480 = glam_release!(__active_13422_to_sparse_13480, glam_args)
                        end
                    else
                        __active_13422_alt_13470 = glam_release!(__active_13422_alt_13470, glam_args)
                        __active_13422_alt_13470 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(__D_bucket_13380_prev_13421, 0), ))
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_e5ee6938da7a4c13a8f122b1d73702f6(__D_bucket_13380_prev_13421, _D_bucket_13380, __active_13420_alt_13459, __active_13422_use_dense_13474, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_alt_13470, finch_size(__D_bucket_13380_prev_13421, 0))
                    end
                    __active_13422_in_dense_13472 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, __active_13422_use_dense_13474, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_a1fa8860c044427da9e3b6c22db55b51(__active_13422_use_dense_13474, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, __active_13422_in_dense_13472)
                    if __active_13422_use_dense_13474[]
                        __active_13422_use_dense_13474 = glam_release!(__active_13422_use_dense_13474, glam_args)
                        _D_reached_heavy_13402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13385, 1), ))
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, _D_bucket_13380, _D_reached_heavy_13402, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_4777cf96933d4d2bb5c2019d7e677b11(_active_13422, _D_bucket_13380, __D_bucket_13380_prev_13421, _G_H_13385, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, _G_L_13382, _active_13420, _bucket_13396, _delta_13378, _start_13379, D, _D_reached_heavy_13402, finch_size(_active_13422, 0), finch_size(_G_H_13385, 1))
                    else
                        __active_13422_use_dense_13474 = glam_release!(__active_13422_use_dense_13474, glam_args)
                        _D_reached_heavy_13402 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13385, 1), ))
                        (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, _D_bucket_13380, _D_reached_heavy_13402, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, ) = kernel_49cade2163754f7abf5c672136d66c88(__active_13422_alt_13470, _D_bucket_13380, __D_bucket_13380_prev_13421, _G_H_13385, __active_13420_alt_13459, __active_13422_in_dense_13472, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _delta_13378, _start_13379, D, _D_reached_heavy_13402, finch_size(__active_13422_alt_13470, 0), finch_size(_G_H_13385, 1))
                    end
                    _remaining_13397 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_13404 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_13396_local_15982 = Finch.Scalar{0, Int64}(0)
                    __start_13379_local_15985 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_13378_local_15988 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_13397_local_15991 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _bucket_13396, _condition_13404, _delta_13378, _start_13379, D, ) = kernel_5229f72022164d8f9c984342b216d0e7(D, _D_reached_heavy_13402, _bucket_13396, _start_13379, _delta_13378, __D_bucket_13380_prev_13421, __active_13420_alt_13459, __active_13422_alt_13470, __active_13422_in_dense_13472, _D_bucket_13380, _G_H_13385, _G_L_13382, _active_13420, _active_13422, _remaining_13397, _condition_13404, __bucket_13396_local_15982, __start_13379_local_15985, __delta_13378_local_15988, __remaining_13397_local_15991, finch_size(D, 0))
                    __bucket_13396_local_15982 = glam_release!(__bucket_13396_local_15982, glam_args)
                    __delta_13378_local_15988 = glam_release!(__delta_13378_local_15988, glam_args)
                    __remaining_13397_local_15991 = glam_release!(__remaining_13397_local_15991, glam_args)
                    __start_13379_local_15985 = glam_release!(__start_13379_local_15985, glam_args)
                    _D_reached_heavy_13402 = glam_release!(_D_reached_heavy_13402, glam_args)
                    _remaining_13397 = glam_release!(_remaining_13397, glam_args)
                end
                _condition_13404 = glam_release!(_condition_13404, glam_args)
                __active_13422_in_alt_13481 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13422_in_alt_13481, D, ) = kernel_4f82738b478a4b93a8752c9caf233cca(__active_13422_in_dense_13472, D, __active_13422_in_alt_13481)
                __D_bucket_13380_prev_13421 = glam_release!(__D_bucket_13380_prev_13421, glam_args)
                __active_13420_alt_13459 = glam_release!(__active_13420_alt_13459, glam_args)
                __active_13422_alt_13470 = glam_release!(__active_13422_alt_13470, glam_args)
                __active_13422_in_dense_13472 = glam_release!(__active_13422_in_dense_13472, glam_args)
                _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
                _G_H_13385 = glam_release!(_G_H_13385, glam_args)
                _G_L_13382 = glam_release!(_G_L_13382, glam_args)
                _active_13420 = glam_release!(_active_13420, glam_args)
                _active_13422 = glam_release!(_active_13422, glam_args)
                _bucket_13396 = glam_release!(_bucket_13396, glam_args)
                _delta_13378 = glam_release!(_delta_13378, glam_args)
                _start_13379 = glam_release!(_start_13379, glam_args)
                if __active_13422_in_alt_13481[]
                    __active_13422_in_alt_13481 = glam_release!(__active_13422_in_alt_13481, glam_args)
                else
                    __active_13422_in_alt_13481 = glam_release!(__active_13422_in_alt_13481, glam_args)
                end
                break
            end
            _condition_13404 = glam_release!(_condition_13404, glam_args)
            _D_bucket_13380 = glam_release!(_D_bucket_13380, glam_args)
            _G_H_13385 = glam_release!(_G_H_13385, glam_args)
            _G_L_13382 = glam_release!(_G_L_13382, glam_args)
            _bucket_13396 = glam_release!(_bucket_13396, glam_args)
            _delta_13378 = glam_release!(_delta_13378, glam_args)
            _start_13379 = glam_release!(_start_13379, glam_args)
        end
    else
        _condition_13407 = glam_release!(_condition_13407, glam_args)
        _init_arg_13416 = glam_size(D, 0)
        _changed_13414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13414, _init_arg_13416, D, G, ) = kernel_aa505eea5eb945cd98a586d33a32da4d(_init_arg_13416, D, G, _changed_13414)
        while _changed_13414[]
            _changed_13414 = glam_release!(_changed_13414, glam_args)
            _D_prev_13423 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (_D_prev_13423, _init_arg_13416, D, G, ) = kernel_c687689d10b44b4da63ae437fcf41771(D, _init_arg_13416, G, _D_prev_13423, finch_size(D, 0))
            _active_13424 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13416[]))), Int(_init_arg_13416[])))
            _init_arg_13416 = glam_release!(_init_arg_13416, glam_args)
            __active_13424_nnz_count_13485 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13424_nnz_count_13485 = glam_release!(__active_13424_nnz_count_13485, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_13414_local_16040 = Finch.Scalar{false, Bool}(false)
            (_D_prev_13423, _active_13424, _changed_13414, D, G, ) = kernel_9da855e5993942efa3dd590a798c546b(D, G, _D_prev_13423, _active_13424, D_new, _changed_13414, __changed_13414_local_16040, finch_size(D, 0))
            __changed_13414_local_16040 = glam_release!(__changed_13414_local_16040, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_13483 = glam_size(_active_13424, 0)
            __active_13424_alt_13482 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(false, fill(Bool(false), Int(_init_arg_13483[]))), Int(_init_arg_13483[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13483[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13483 = glam_release!(_init_arg_13483, glam_args)
            __active_13424_in_dense_13484 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13424_alt_13482, __active_13424_in_dense_13484, _D_prev_13423, _active_13424, _changed_13414, D, G, ) = kernel_b1cc97b03242422fa10fac0e9dd748f1(__active_13424_alt_13482, _D_prev_13423, _active_13424, _changed_13414, D, G, __active_13424_in_dense_13484)
            while _changed_13414[]
                _changed_13414 = glam_release!(_changed_13414, glam_args)
                __active_13424_size_13487 = glam_size(_active_13424, 0)
                __active_13424_in_dense_13484 = glam_release!(__active_13424_in_dense_13484, glam_args)
                ___active_13424_alt_13482_size_13488 = glam_size(__active_13424_alt_13482, 0)
                __active_13424_est_13489 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_13424_use_dense_13486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13424_alt_13482, __active_13424_use_dense_13486, _D_prev_13423, _active_13424, D, G, ) = kernel_3ce6da1c303a4c64a0e51bd95810154c(___active_13424_alt_13482_size_13488, __active_13424_size_13487, __active_13424_alt_13482, _D_prev_13423, _active_13424, D, G, __active_13424_est_13489, __active_13424_use_dense_13486)
                ___active_13424_alt_13482_size_13488 = glam_release!(___active_13424_alt_13482_size_13488, glam_args)
                __active_13424_est_13489 = glam_release!(__active_13424_est_13489, glam_args)
                __active_13424_size_13487 = glam_release!(__active_13424_size_13487, glam_args)
                if __active_13424_use_dense_13486[]
                    _active_13424 = glam_release!(_active_13424, glam_args)
                    _active_13424 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(_D_prev_13423, 0), ))
                    __active_13424_nnz_count_13485 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_13424_nnz_count_13485_local_16113 = Finch.Scalar{0, Int64}(0)
                    (__active_13424_alt_13482, _D_prev_13423, _active_13424, D, G, __active_13424_nnz_count_13485, ) = kernel_f535ded8323049368c37e867c4a40a8d(_D_prev_13423, D, __active_13424_alt_13482, G, _active_13424, __active_13424_nnz_count_13485, ___active_13424_nnz_count_13485_local_16113, finch_size(_D_prev_13423, 0))
                    ___active_13424_nnz_count_13485_local_16113 = glam_release!(___active_13424_nnz_count_13485_local_16113, glam_args)
                    __active_13424_use_dense_13486 = glam_release!(__active_13424_use_dense_13486, glam_args)
                    __active_13424_stored_13490 = glam_nnz(_active_13424, __active_13424_nnz_count_13485, 0)
                    __active_13424_nnz_count_13485 = glam_release!(__active_13424_nnz_count_13485, glam_args)
                    __active_13424_size_13491 = glam_size(_active_13424, 0)
                    __active_13424_use_dense_13486 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13424_to_sparse_13492 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13424_alt_13482, __active_13424_to_sparse_13492, __active_13424_use_dense_13486, _D_prev_13423, _active_13424, D, G, ) = kernel_3b6e4b20740b495d99fddf6ace6feaf1(__active_13424_stored_13490, __active_13424_size_13491, __active_13424_alt_13482, _D_prev_13423, _active_13424, D, G, __active_13424_use_dense_13486, __active_13424_to_sparse_13492)
                    __active_13424_size_13491 = glam_release!(__active_13424_size_13491, glam_args)
                    __active_13424_stored_13490 = glam_release!(__active_13424_stored_13490, glam_args)
                    if __active_13424_to_sparse_13492[]
                        __active_13424_to_sparse_13492 = glam_release!(__active_13424_to_sparse_13492, glam_args)
                        __active_13424_alt_13482 = glam_release!(__active_13424_alt_13482, glam_args)
                        __active_13424_alt_13482 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_active_13424, 0), ))
                        (__active_13424_alt_13482, __active_13424_use_dense_13486, _D_prev_13423, _active_13424, D, G, ) = kernel_419d75155ded490b913cb7e9622da343(_active_13424, __active_13424_use_dense_13486, _D_prev_13423, D, G, __active_13424_alt_13482, finch_size(_active_13424, 0))
                    else
                        __active_13424_to_sparse_13492 = glam_release!(__active_13424_to_sparse_13492, glam_args)
                    end
                else
                    __active_13424_alt_13482 = glam_release!(__active_13424_alt_13482, glam_args)
                    __active_13424_alt_13482 = glam_acquire(glam_alloc_9, GLAM_POOL_9, (finch_size(_D_prev_13423, 0), ))
                    (__active_13424_alt_13482, __active_13424_use_dense_13486, _D_prev_13423, _active_13424, D, G, ) = kernel_7a1b163f7c3749f7a2c4a7e7250c787a(_D_prev_13423, D, __active_13424_use_dense_13486, _active_13424, G, __active_13424_alt_13482, finch_size(_D_prev_13423, 0))
                end
                __active_13424_in_dense_13484 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13424_alt_13482, __active_13424_in_dense_13484, __active_13424_use_dense_13486, _D_prev_13423, _active_13424, D, G, ) = kernel_183bea38d4dc4015ab48404669b09b25(__active_13424_use_dense_13486, __active_13424_alt_13482, _D_prev_13423, _active_13424, D, G, __active_13424_in_dense_13484)
                if __active_13424_use_dense_13486[]
                    __active_13424_use_dense_13486 = glam_release!(__active_13424_use_dense_13486, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_13424_alt_13482, __active_13424_in_dense_13484, _D_prev_13423, _active_13424, D, D_new, G, ) = kernel_4a2206f72de946f283a79d9125698f47(_active_13424, D, _D_prev_13423, G, __active_13424_alt_13482, __active_13424_in_dense_13484, D_new, finch_size(_active_13424, 0), finch_size(G, 1))
                else
                    __active_13424_use_dense_13486 = glam_release!(__active_13424_use_dense_13486, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_13424_alt_13482, __active_13424_in_dense_13484, _D_prev_13423, _active_13424, D, D_new, G, ) = kernel_afdd7621778f45c4a7c0ff3bc23f40e4(__active_13424_alt_13482, D, _D_prev_13423, G, __active_13424_in_dense_13484, _active_13424, D_new, finch_size(__active_13424_alt_13482, 0), finch_size(G, 1))
                end
                _changed_13414 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_13414_local_16271 = Finch.Scalar{false, Bool}(false)
                (__active_13424_alt_13482, __active_13424_in_dense_13484, _D_prev_13423, _active_13424, _changed_13414, D, G, ) = kernel_b77d849e2c094770803e2a1af02ddfc2(D, D_new, _D_prev_13423, __active_13424_alt_13482, __active_13424_in_dense_13484, _active_13424, G, _changed_13414, __changed_13414_local_16271, finch_size(D, 0))
                __changed_13414_local_16271 = glam_release!(__changed_13414_local_16271, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_13414 = glam_release!(_changed_13414, glam_args)
            __active_13424_in_alt_13493 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13424_in_alt_13493, D, ) = kernel_4f82738b478a4b93a8752c9caf233cca(__active_13424_in_dense_13484, D, __active_13424_in_alt_13493)
            __active_13424_alt_13482 = glam_release!(__active_13424_alt_13482, glam_args)
            __active_13424_in_dense_13484 = glam_release!(__active_13424_in_dense_13484, glam_args)
            _D_prev_13423 = glam_release!(_D_prev_13423, glam_args)
            _active_13424 = glam_release!(_active_13424, glam_args)
            if __active_13424_in_alt_13493[]
                __active_13424_in_alt_13493 = glam_release!(__active_13424_in_alt_13493, glam_args)
            else
                __active_13424_in_alt_13493 = glam_release!(__active_13424_in_alt_13493, glam_args)
            end
            break
        end
        _changed_13414 = glam_release!(_changed_13414, glam_args)
        _init_arg_13416 = glam_release!(_init_arg_13416, glam_args)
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
