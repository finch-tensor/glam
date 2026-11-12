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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#4607 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#4608 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#4607_local#4753 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#4608, D, G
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
    Finch.@finch_kernel function kernel_982e42f238864f0f81cac27d728b1fd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#4576_local#4770 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#4575, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_bd4e4bcfa03b4a0989f44af0c04c4e34(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#4586 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#4606 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#4575_local#4795 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#4586_local#4798 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#4577, #condition#4606, #delta#4575, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_bce5ab9f880b4352a927328fdde3edd5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#4588 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4594 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#4577, #bucket#4587, #condition#4594, #delta#4575, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e0f9a01389424bfb8b1025f2fe5ce938(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#4609 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4622_alt#4649, #active#4622, #bucket#4587, #changed#4609, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_b89af2e06a3e466fac00e14386791a4c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4591 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#4609 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#4589_local#4941 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4590_local#4944 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#4609_local#4947 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_in_dense#4652, #active#4622, #bucket#4587, #changed#4609, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_301be627ac294e07ae8efbd3aa2e64d3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#4589_local#5032 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4590_local#5035 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_aa0d8b6f83924cfdb28ab2e81e8c4ed1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#4577_stored#4657 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_stored#4658 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_size#4655 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4622_size#4656 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_est#4659 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_use_dense#4654 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_use_dense#4654, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_1a1cc9fdd5cc440697a352a08c14ad0c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v17,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 8
# arguments: ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_nnz_count#4653 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4622_nnz_count#4653_local#5156 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4622_alt#4649, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G, ##active#4622_nnz_count#4653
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
    Finch.@finch_kernel function kernel_db8d1f3ca56e4b57afd1665a5b1775dc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        return v2,v1,v3,v11,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 9
# arguments: ##active#4622_stored#4660 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_stored#4661 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_size#4662 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4622_size#4663 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_use_dense#4654 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4622_to_sparse#4664 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4622_alt#4649, ##active#4622_to_sparse#4664, ##active#4622_use_dense#4654, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_370aa9ef199e4e8f8b4ddd14f6aacef1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v16,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 10
# arguments: #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_use_dense#4654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4622_alt#4649, ##active#4622_use_dense#4654, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_a3ebfdcdf500463aaa2c2db8ccbc0158(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v24 = 1:v12
            for v25 = 1:v13
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        v11[v25,v24] <<Finch.initwrite(Inf)>>= v26
                    end
                end
            end
        end
        return v11,v1,v2,v3,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 11
# arguments: ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_use_dense#4654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4622_alt#4649, ##active#4622_use_dense#4654, #D_bucket#4577, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_fa6b0805814f4f56acd32ad980c92bf8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
        return v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#4622_use_dense#4654 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_in_dense#4652, ##active#4622_use_dense#4654, #D_prev#4610, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_f967893cd6f8432a8f92d2dcc0d25b87(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v13 .= Inf
        for v28 = 1:v14
            for v29 = 1:v15
                v13[v29,v28] <<Finch.initwrite(Inf)>>= v1[v29,v28]
            end
        end
        return v13,v2,v12,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 13
# arguments: #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4591 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_in_dense#4652, #D_prev#4610, #D_reached#4591, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_0e8966e39150447ca4269a2c04fba7d7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        for v30 = 1:v16
                            let v31 = v1[v30,v28]
                                if !isequal((v29 + v31),Inf)
                                    v12[v30,v27] <<min>>= (v29 + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v12,v0,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 14
# arguments: ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4591 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_in_dense#4652, #D_prev#4610, #D_reached#4591, #active#4622, #bucket#4587, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_24c358845c784d9b9699754c6aec4b46(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v16)
        v12 .= Inf
        for v27 = 1:v13
            for v28 = 1:v14
                let v29 = v0[v28,v27]
                    if !isequal(v29,Inf)
                        for v30 = 1:v16
                            let v31 = v1[v30,v28]
                                if !isequal((v29 + v31),Inf)
                                    v12[v30,v27] <<min>>= (v29 + v31)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11,v1
    end
end)

# block kernel 15
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4591 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4610 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4621 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4590 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4589 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#4609 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4609_local#5461 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4621, ##active#4622_alt#4649, ##active#4622_in_dense#4652, #active#4622, #bucket#4587, #changed#4609, #delta#4575, #hi#4590, #lo#4589, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_e016bfa2f547400a9e9069e645f46ea4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##active#4622_in_dense#4652 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_in_alt#4665 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4622_alt#4649, ##active#4622_in_alt#4665, #active#4622, #bucket#4587, #delta#4575, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_32eb120900cf4f05ae48b2e296724447(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4622_nnz_count#4653 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4622_nnz_count#4653_local#5490 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4622_alt#4649, #active#4622, #bucket#4587, #delta#4575, #start#4576, D, G, ##active#4622_nnz_count#4653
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
    Finch.@finch_kernel function kernel_c68efdd1ac924a9e81e93ea0915b55cd(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #bucket#4587 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4622_alt#4649 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4622 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#4588 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4594 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#4587_local#4978 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#4576_local#4981 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#4575_local#4984 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#4588_local#4987 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4622_alt#4649, #active#4622, #bucket#4587, #condition#4594, #delta#4575, #start#4576, D, G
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
    Finch.@finch_kernel function kernel_84715602bf28484c952766bd26541b75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#4596 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4605 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#4575_local#4857 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#4577, #G_H#4583, #G_L#4580, #bucket#4595, #condition#4605, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_a4cf11844bc44b1d869c662dae7b4cb3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#4577, #G_H#4583, #G_L#4580, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_ffd5a5dd001a473c90b7a4a4be08e100(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#4597_local#5555 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4598_local#5558 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_d12c1056f87c4316ac7a3f3b58f8fbd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#4637 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4638 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #bucket#4595, #delta#4575, #hi#4598, #init_arg#4637, #init_arg#4638, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_42a7fd72a5f743d4b9eba1aed797a893(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4613_local#5652 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4623, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_eb3fa494fb8745668af20416e7d8d54e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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
# arguments: ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_in_dense#4669, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_5ffc1cf90dcc45fa9795b4dcd9ade136(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#4597_local#5743 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4598_local#5746 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_098f0e7b14604e7494fc698992276dd1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
# arguments: ##D_bucket#4577_stored#4674 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_stored#4675 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_size#4672 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_size#4673 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_est#4676 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_use_dense#4671 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_use_dense#4671, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_3738e9fa317f44e58a63c129fe5897bc(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(v2[] * v3[]))
        v18[] := (v17[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v18,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 27
# arguments: ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_nnz_count#4670 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4624_nnz_count#4670_local#5875 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4624_alt#4666, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D, ##active#4624_nnz_count#4670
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
    Finch.@finch_kernel function kernel_f0b4a835ead6482e8cf1d546cb3bd178(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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
        return v2,v1,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 28
# arguments: ##active#4624_stored#4677 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_stored#4678 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_size#4679 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_size#4680 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4671 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4624_to_sparse#4681 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4624_alt#4666, ##active#4624_to_sparse#4681, ##active#4624_use_dense#4671, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9a4d33488f874ac89444f7510d4de85f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v4,v17,v16,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 29
# arguments: #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4671 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4624_alt#4666, ##active#4624_use_dense#4671, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v13 = 1
        v14 = 1
    Finch.@finch_kernel function kernel_426938f53e2c48b38a0faff6a4c77a53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
        return v12,v1,v2,v3,v4,v5,v0,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 30
# arguments: ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4671 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4624_alt#4666, ##active#4624_use_dense#4671, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_8b1484c47963464b84bfeb61ca4b661a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        return v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#4624_use_dense#4671 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_in_dense#4669, ##active#4624_use_dense#4671, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_f74ed0a55fad41a5b1434169d93221a3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        v14 .= Inf
        for v31 = 1:v15
            for v32 = 1:v16
                v14[v32,v31] <<Finch.initwrite(Inf)>>= v1[v32,v31]
            end
        end
        return v14,v2,v13,v0,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 32
# arguments: #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_in_dense#4669, #D_bucket#4577, #D_prev#4614, #D_reached#4599, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v18 = 1
    Finch.@finch_kernel function kernel_6cb66fb08e0e42deae1ba070d55cd77d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        for v36 = 1:v18
                            let v37 = v1[v36,v34]
                                if !isequal((v35 + v37),Inf)
                                    v14[v36,v33] <<min>>= (v35 + v37)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v14,v7,v1,v0,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 33
# arguments: ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_in_dense#4669, #D_bucket#4577, #D_prev#4614, #D_reached#4599, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v18 = 1
    Finch.@finch_kernel function kernel_a892e478342f44c185ddd455a747ec26(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v33 = 1:v15
            for v34 = 1:v16
                let v35 = v0[v34,v33]
                    if !isequal(v35,Inf)
                        for v36 = 1:v18
                            let v37 = v1[v36,v34]
                                if !isequal((v35 + v37),Inf)
                                    v14[v36,v33] <<min>>= (v35 + v37)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v0,v3,v4,v5,v14,v6,v1,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 34
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4666 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4613_local#6220 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4623, ##active#4624_alt#4666, ##active#4624_in_dense#4669, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_b336fd9e189143fe94178db627cd1d37(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##active#4624_in_dense#4669 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_alt#4682 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4624_in_alt#4682, #D_bucket#4577, #G_H#4583, #G_L#4580, #bucket#4595, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_30f1ac722ac74f6f9ddfbe73338201e6(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#4641 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4642 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, #D_bucket#4577, #G_H#4583, #G_L#4580, #bucket#4595, #delta#4575, #init_arg#4641, #init_arg#4642, #start#4576, D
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
    Finch.@finch_kernel function kernel_68a50fd62a0243be9affb7c9df8dedd6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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
# arguments: #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#4641 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4642 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#4602 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#4596 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4605 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#4595_local#6304 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#4576_local#6307 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#4575_local#6310 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#4596_local#6313 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#4577_prev#4625, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4626, #bucket#4595, #condition#4605, #delta#4575, #init_arg#4641, #init_arg#4642, #start#4576, D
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
    Finch.@finch_kernel function kernel_0bdf06ef2be0479a8ee6a1dc032341df(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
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
# arguments: ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4605 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4625, ##active#4626_alt#4699, ##active#4626_in_dense#4702, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #condition#4605, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_cc805d757ac746f0b8b575083d673437(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_6a5261c5b18e414d990c0248165d0e75(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#4597_local#6489 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4598_local#6492 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#4613_local#6495 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_dense#4686, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_21b4f0ae44b2428f9103ac6e84967762(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22,v23)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##lo#4597_local#6556 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#4598_local#6559 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_439cc810d8764ecbbc3565a34e18a09a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
# arguments: ##D_bucket#4577_stored#4690 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_stored#4691 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_size#4688 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_size#4689 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_est#4692 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_use_dense#4687 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_use_dense#4687, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_dcb0447862c246429a1d2facd81de615(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
        v20[] := min((v0[] * v1[]),(v2[] * v3[]))
        v21[] := (v20[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v21,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19
    end
end)

# block kernel 43
# arguments: ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_nnz_count#4670 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4624_nnz_count#4670_local#6732 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D, ##active#4624_nnz_count#4670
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
    Finch.@finch_kernel function kernel_1e46b91888ac4be6bc03c3375273cd93(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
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
        return v2,v3,v4,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ##active#4624_stored#4693 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_stored#4694 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4624_size#4695 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_size#4696 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4687 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4624_to_sparse#4697 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_to_sparse#4697, ##active#4624_use_dense#4687, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v18 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v20 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_9ebd02703413416594ebc72e0bc28ca4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v19[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v20 .= false
        v20[] <<Finch.initwrite(false)>>= !(v19[])
        return v4,v5,v20,v19,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18
    end
end)

# block kernel 45
# arguments: #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4687 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_use_dense#4687, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_7c6e78fac0194fc294e251ac0ac2e6db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v36 = 1:v16
            for v37 = 1:v17
                let v38 = v0[v37,v36]
                    if !isequal(v38,Inf)
                        v15[v37,v36] <<Finch.initwrite(Inf)>>= v38
                    end
                end
            end
        end
        return v1,v15,v2,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 46
# arguments: ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_use_dense#4687 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_use_dense#4687, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_f42ce966bcd24e619cad26c566267405(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
        return v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#4624_use_dense#4687 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_dense#4686, ##active#4624_use_dense#4687, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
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
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_d8b2e2dc3fdc405380caf51369a26583(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        v17 .= Inf
        for v40 = 1:v18
            for v41 = 1:v19
                v17[v41,v40] <<Finch.initwrite(Inf)>>= v1[v41,v40]
            end
        end
        return v17,v2,v3,v16,v0,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 48
# arguments: #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_dense#4686, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #D_reached#4599, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v21 = 1
    Finch.@finch_kernel function kernel_ebda8ffdb4ad4b5796dabbebdbf71a3a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        for v45 = 1:v21
                            let v46 = v1[v45,v43]
                                if !isequal((v44 + v46),Inf)
                                    v17[v45,v42] <<min>>= (v44 + v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v7,v8,v17,v9,v1,v0,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 49
# arguments: ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_dense#4686, ##active#4626_alt#4699, #D_bucket#4577, #D_prev#4614, #D_reached#4599, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v21 = 1
    Finch.@finch_kernel function kernel_9fe1241be0ef437397ae1e0ca24f7933(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v21)
        v17 .= Inf
        for v42 = 1:v18
            for v43 = 1:v19
                let v44 = v0[v43,v42]
                    if !isequal(v44,Inf)
                        for v45 = 1:v21
                            let v46 = v1[v45,v43]
                                if !isequal((v44 + v46),Inf)
                                    v17[v45,v42] <<min>>= (v44 + v46)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v6,v7,v17,v8,v1,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 50
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#4599 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4614 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4623 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#4598 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#4597 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#4613 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4613_local#7161 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#4577_prev#4623, ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_dense#4686, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #changed#4613, #delta#4575, #hi#4598, #lo#4597, #start#4576, D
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
    Finch.@finch_kernel function kernel_a18306ca159d4fba9f78729d91124db3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#4624_in_dense#4686 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_in_alt#4698 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4624_in_alt#4698, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_ba72e799d6264b3b8082546d15fd364d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_nnz_count#4670 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4624_nnz_count#4670_local#7210 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D, ##active#4624_nnz_count#4670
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
    Finch.@finch_kernel function kernel_2cc3e2bc86574a338c6f724b7cb2e6ef(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#4577_stored#4707 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_stored#4708 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4626_size#4705 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4626_size#4706 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_est#4709 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4626_use_dense#4704 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_use_dense#4704, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_0500535f38a344d6b2ff7570b22eede1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min((v0[] * v1[]),(v2[] * v3[]))
        v17[] := (v16[] > (0.04 * (v2[] * v3[])))
        return v4,v5,v6,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 54
# arguments: ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_nnz_count#4703 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4626_nnz_count#4703_local#7313 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4624_alt#4683, ##active#4626_alt#4699, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D, ##active#4626_nnz_count#4703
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
    Finch.@finch_kernel function kernel_ebfd33023aa448dc9f4d0ee3aa9addc1(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
        return v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10,v12
    end
end)

# block kernel 55
# arguments: ##active#4626_stored#4710 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4626_stored#4711 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4626_size#4712 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4626_size#4713 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_use_dense#4704 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4626_to_sparse#4714 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_to_sparse#4714, ##active#4626_use_dense#4704, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_af1067c456b243be82c07ec0af1625e7(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v4,v5,v16,v15,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 56
# arguments: #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_use_dense#4704 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_use_dense#4704, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_2604f99278d44c3683b9f274e91bdd5e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= Inf
        for v28 = 1:v12
            for v29 = 1:v13
                let v30 = v0[v29,v28]
                    if !isequal(v30,Inf)
                        v11[v29,v28] <<Finch.initwrite(Inf)>>= v30
                    end
                end
            end
        end
        return v1,v11,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10
    end
end)

# block kernel 57
# arguments: ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_use_dense#4704 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_use_dense#4704, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_dfdd4f26fdf647f0ab4bee89da01c5b2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
        return v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#4626_use_dense#4704 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_in_dense#4702, ##active#4626_use_dense#4704, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_cc4e68c3721141cab2bb88560ef1bda5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= v0[]
        v13 .= Inf
        for v32 = 1:v14
            for v33 = 1:v15
                v13[v33,v32] <<Finch.initwrite(Inf)>>= v1[v33,v32]
            end
        end
        return v13,v2,v3,v12,v0,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 59
# arguments: #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#4602 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_in_dense#4702, #D_bucket#4577, #D_reached_heavy#4602, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v14 = 1
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_9fdf2bf5d713479ba2818114c1e66ca5(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v0[v35,v34]
                    if !isequal(v36,Inf)
                        for v37 = 1:v17
                            let v38 = v1[v37,v35]
                                if !isequal((v36 + v38),Inf)
                                    v13[v37,v34] <<min>>= (v36 + v38)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v5,v6,v13,v1,v7,v8,v0,v9,v10,v11,v12
    end
end)

# block kernel 60
# arguments: ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#4602 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_in_dense#4702, #D_bucket#4577, #D_reached_heavy#4602, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #delta#4575, #start#4576, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v17 = 1
    Finch.@finch_kernel function kernel_3dc191c8f05747afae0de5579f65e25f(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v34 = 1:v14
            for v35 = 1:v15
                let v36 = v0[v35,v34]
                    if !isequal(v36,Inf)
                        for v37 = 1:v17
                            let v38 = v1[v37,v35]
                                if !isequal((v36 + v38),Inf)
                                    v13[v37,v34] <<min>>= (v36 + v38)
                                end
                            end
                        end
                    end
                end
            end
        end
        return v2,v3,v0,v4,v5,v13,v1,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 61
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#4602 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#4595 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#4576 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#4575 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#4577_prev#4625 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4624_alt#4683 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_alt#4699 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#4577 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#4583 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#4580 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4624 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4626 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #remaining#4596 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#4605 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#4595_local#7660 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#4576_local#7663 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#4575_local#7666 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#4596_local#7669 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#4577_prev#4625, ##active#4624_alt#4683, ##active#4626_alt#4699, ##active#4626_in_dense#4702, #D_bucket#4577, #G_H#4583, #G_L#4580, #active#4624, #active#4626, #bucket#4595, #condition#4605, #delta#4575, #start#4576, D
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
    Finch.@finch_kernel function kernel_edbe42c3c47b4b3e9ec158e5dd86cf9b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21)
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
# arguments: ##active#4626_in_dense#4702 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4626_in_alt#4715 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4626_in_alt#4715, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_068215aa1d274aa6a1a4ee9dc177b7af(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#4619 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4620 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#4617 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#4617, #init_arg#4619, #init_arg#4620, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_63af539e6486457aa391a01d5a48311c(v0,v1,v2,v3,v4)
        v4[] := true
        return v4,v0,v1,v2,v3
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#4619 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#4620 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_prev#4627, #init_arg#4619, #init_arg#4620, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_f73acc5603f44c75b75892267475fa24(v0,v1,v2,v3,v4,v5,v6)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#4617 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4617_local#7733 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#4627, #active#4628, #changed#4617, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_ca8fb43bc28a4674b48d7cb315cbedc8(v0,v1,v2,v3,v4,v5,v6,v7,v8)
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
# arguments: ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#4617 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4628_alt#4716, ##active#4628_in_dense#4719, #D_prev#4627, #active#4628, #changed#4617, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_400f6693c1f7421d998d99ce31b364a2(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: #D_stored#4724 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#4725 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4628_size#4722 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4628_size#4723 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_est#4726 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4628_use_dense#4721 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4628_alt#4716, ##active#4628_use_dense#4721, #D_prev#4627, #active#4628, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1547a077916b45d2b9cfc3af1a05988b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := min((v0[] * v1[]),(v2[] * v3[]))
        v10[] := (v9[] > (0.04 * (v2[] * v3[])))
        return v4,v10,v5,v6,v7,v8
    end
end)

# block kernel 68
# arguments: #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_nnz_count#4720 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#4628_nnz_count#4720_local#7824 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#4628_alt#4716, #active#4628, D, G, ##active#4628_nnz_count#4720
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_6da89a8210144589b7521b9551304982(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v4 .= Inf
        v6 .= 0
        for v17 = 1:v7
            for v18 = 1:v8
                let v19 = v1[v18,v17]
                    let v20 = v0[v18,v17]
                        v4[v18,v17] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v20,v19),v19,Inf)
                        v6[] += !isequal(ifelse(!isequal(v20,v19),v19,Inf),Inf)
                    end
                end
            end
        end
        v5 .= 0
        v5[] := v6[]
        return v2,v4,v1,v3,v5
    end
end)

# block kernel 69
# arguments: ##active#4628_stored#4727 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4628_stored#4728 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#4628_size#4729 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4628_size#4730 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_use_dense#4721 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#4628_to_sparse#4731 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4628_alt#4716, ##active#4628_to_sparse#4731, ##active#4628_use_dense#4721, #active#4628, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_387dc08176864eef978c070c794ac025(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := ((v0[] * v1[]) > (0.04 * (v2[] * v3[])))
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v8[])
        return v4,v9,v8,v5,v6,v7
    end
end)

# block kernel 70
# arguments: #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_use_dense#4721 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4628_alt#4716, ##active#4628_use_dense#4721, #active#4628, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = 1
        v6 = 1
    Finch.@finch_kernel function kernel_eb55c3b8067d498da17502dd0faffbd1(v0,v1,v2,v3,v4,v5,v6)
        v4 .= Inf
        for v13 = 1:v5
            for v14 = 1:v6
                let v15 = v0[v14,v13]
                    if !isequal(v15,Inf)
                        v4[v14,v13] <<Finch.initwrite(Inf)>>= v15
                    end
                end
            end
        end
        return v4,v1,v0,v2,v3
    end
end)

# block kernel 71
# arguments: #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_use_dense#4721 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4628_alt#4716, ##active#4628_use_dense#4721, #active#4628, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_296a560abe594257aa88d611b7b6ac59(v0,v1,v2,v3,v4,v5,v6,v7)
        v5 .= Inf
        for v16 = 1:v6
            for v17 = 1:v7
                let v18 = v1[v17,v16]
                    let v19 = v0[v17,v16]
                        if !isequal(ifelse(!isequal(v19,v18),v18,Inf),Inf)
                            v5[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v19,v18),v18,Inf)
                        end
                    end
                end
            end
        end
        return v5,v2,v3,v1,v4
    end
end)

# block kernel 72
# arguments: ##active#4628_use_dense#4721 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4628_alt#4716, ##active#4628_in_dense#4719, ##active#4628_use_dense#4721, #D_prev#4627, #active#4628, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_17fe440a95b04aa88eb4fdcb34181e6d(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v0[]
        v6 .= Inf
        for v17 = 1:v7
            for v18 = 1:v8
                v6[v18,v17] <<Finch.initwrite(Inf)>>= v1[v18,v17]
            end
        end
        return v2,v5,v0,v6,v3,v1,v4
    end
end)

# block kernel 73
# arguments: #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4628_alt#4716, ##active#4628_in_dense#4719, #D_prev#4627, #active#4628, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_a77cedc447704077b6534892413bec3d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v6[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        return v2,v3,v4,v0,v5,v6,v1
    end
end)

# block kernel 74
# arguments: ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf))))
# produces: ##active#4628_alt#4716, ##active#4628_in_dense#4719, #D_prev#4627, #active#4628, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = 1
        v8 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_3a7a7dde098a425cbab223872935fa57(v0,v1,v2,v3,v4,v5,v6,v7,v8,v10)
        v6 .= Inf
        for v19 = 1:v7
            for v20 = 1:v8
                let v21 = v0[v20,v19]
                    if !isequal(v21,Inf)
                        for v22 = 1:v10
                            v6[v22,v19] <<min>>= (v21 + v1[v22,v20])
                        end
                    end
                end
            end
        end
        return v0,v2,v3,v4,v5,v6,v1
    end
end)

# block kernel 75
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#4627 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_alt#4716 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#4628 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#4617 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#4617_local#8015 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#4628_alt#4716, ##active#4628_in_dense#4719, #D_prev#4627, #active#4628, #changed#4617, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_22268048134f46bc94c8869d5a758611(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: ##active#4628_in_dense#4719 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#4628_in_alt#4732 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#4628_in_alt#4732, D
# reuses kernel_068215aa1d274aa6a1a4ee9dc177b7af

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
    local D, _ok_4607, _condition_4608, __ok_4607_local_4753, _delta_4575, _start_4576, __start_4576_local_4770, _init_arg_4578, _init_arg_4579, _D_bucket_4577, _ok_4586, _condition_4606, __delta_4575_local_4795, __ok_4586_local_4798, _bucket_4587, _remaining_4588, _condition_4594, _init_arg_4629, _init_arg_4630, _active_4622, __active_4622_nnz_count_4653, _init_arg_4650, _init_arg_4651, __active_4622_alt_4649, _lo_4589, _hi_4590, _changed_4609, _D_prev_4610, _D_reached_4591, __active_4622_in_dense_4652, __lo_4589_local_4941, __hi_4590_local_4944, __changed_4609_local_4947, __D_bucket_4577_prev_4621, __lo_4589_local_5032, __hi_4590_local_5035, __active_4622_size_4655, __active_4622_size_4656, __D_bucket_4577_stored_4657, __D_bucket_4577_stored_4658, __active_4622_est_4659, __active_4622_use_dense_4654, ___active_4622_nnz_count_4653_local_5156, __active_4622_stored_4660, __active_4622_stored_4661, __active_4622_size_4662, __active_4622_size_4663, __active_4622_to_sparse_4664, __changed_4609_local_5461, __active_4622_in_alt_4665, ___active_4622_nnz_count_4653_local_5490, __bucket_4587_local_4978, __start_4576_local_4981, __delta_4575_local_4984, __remaining_4588_local_4987, _G_L_4580, _G_H_4583, _bucket_4595, _remaining_4596, _condition_4605, __delta_4575_local_4857, _lo_4597, _hi_4598, _changed_4613, _D_prev_4614, __lo_4597_local_5555, __hi_4598_local_5558, _init_arg_4637, _init_arg_4638, __D_bucket_4577_prev_4623, _active_4624, __active_4624_nnz_count_4670, _D_reached_4599, __changed_4613_local_5652, _init_arg_4667, _init_arg_4668, __active_4624_alt_4666, __active_4624_in_dense_4669, __lo_4597_local_5743, __hi_4598_local_5746, __active_4624_size_4672, __active_4624_size_4673, __D_bucket_4577_stored_4674, __D_bucket_4577_stored_4675, __active_4624_est_4676, __active_4624_use_dense_4671, ___active_4624_nnz_count_4670_local_5875, __active_4624_stored_4677, __active_4624_stored_4678, __active_4624_size_4679, __active_4624_size_4680, __active_4624_to_sparse_4681, __changed_4613_local_6220, __active_4624_in_alt_4682, _init_arg_4641, _init_arg_4642, __D_bucket_4577_prev_4625, _active_4626, __active_4626_nnz_count_4703, _D_reached_heavy_4602, __bucket_4595_local_6304, __start_4576_local_6307, __delta_4575_local_6310, __remaining_4596_local_6313, _init_arg_4700, _init_arg_4701, __active_4626_alt_4699, __active_4626_in_dense_4702, _init_arg_4684, _init_arg_4685, __active_4624_alt_4683, __active_4624_in_dense_4686, __lo_4597_local_6489, __hi_4598_local_6492, __changed_4613_local_6495, __lo_4597_local_6556, __hi_4598_local_6559, __active_4624_size_4688, __active_4624_size_4689, __D_bucket_4577_stored_4690, __D_bucket_4577_stored_4691, __active_4624_est_4692, __active_4624_use_dense_4687, ___active_4624_nnz_count_4670_local_6732, __active_4624_stored_4693, __active_4624_stored_4694, __active_4624_size_4695, __active_4624_size_4696, __active_4624_to_sparse_4697, __changed_4613_local_7161, __active_4624_in_alt_4698, ___active_4624_nnz_count_4670_local_7210, __active_4626_size_4705, __active_4626_size_4706, __D_bucket_4577_stored_4707, __D_bucket_4577_stored_4708, __active_4626_est_4709, __active_4626_use_dense_4704, ___active_4626_nnz_count_4703_local_7313, __active_4626_stored_4710, __active_4626_stored_4711, __active_4626_size_4712, __active_4626_size_4713, __active_4626_to_sparse_4714, __bucket_4595_local_7660, __start_4576_local_7663, __delta_4575_local_7666, __remaining_4596_local_7669, __active_4626_in_alt_4715, _init_arg_4619, _init_arg_4620, _changed_4617, _D_prev_4627, _active_4628, __active_4628_nnz_count_4720, D_new, __changed_4617_local_7733, _init_arg_4717, _init_arg_4718, __active_4628_alt_4716, __active_4628_in_dense_4719, __active_4628_size_4722, __active_4628_size_4723, _D_stored_4724, _D_stored_4725, __active_4628_est_4726, __active_4628_use_dense_4721, ___active_4628_nnz_count_4720_local_7824, __active_4628_stored_4727, __active_4628_stored_4728, __active_4628_size_4729, __active_4628_size_4730, __active_4628_to_sparse_4731, __changed_4617_local_8015, __active_4628_in_alt_4732
    glam_args = (G, S, )
    D = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_4607 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    _condition_4608 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    __ok_4607_local_4753 = Finch.Scalar{true, Bool}(true)
    (_condition_4608, D, G, ) = kernel_982e42f238864f0f81cac27d728b1fd6(S, G, D, _ok_4607, _condition_4608, __ok_4607_local_4753, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    __ok_4607_local_4753 = glam_release!(__ok_4607_local_4753, glam_args)
    _ok_4607 = glam_release!(_ok_4607, glam_args)
    if _condition_4608[]
        _condition_4608 = glam_release!(_condition_4608, glam_args)
        _delta_4575 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _start_4576 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        __start_4576_local_4770 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_4575, _start_4576, D, G, ) = kernel_bd4e4bcfa03b4a0989f44af0c04c4e34(D, G, _delta_4575, _start_4576, __start_4576_local_4770, finch_size(D, 0), finch_size(D, 1))
        __start_4576_local_4770 = glam_release!(__start_4576_local_4770, glam_args)
        _init_arg_4578 = glam_size(D, 0)
        _init_arg_4579 = glam_size(D, 1)
        _D_bucket_4577 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4578[]) * Int(_init_arg_4579[]))), Int(_init_arg_4579[])), Int(_init_arg_4578[])))
        _init_arg_4578 = glam_release!(_init_arg_4578, glam_args)
        _init_arg_4579 = glam_release!(_init_arg_4579, glam_args)
        _ok_4586 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        _condition_4606 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        __delta_4575_local_4795 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_4586_local_4798 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_4577, _condition_4606, _delta_4575, _start_4576, D, G, ) = kernel_bce5ab9f880b4352a927328fdde3edd5(G, _delta_4575, _D_bucket_4577, _start_4576, D, _ok_4586, _condition_4606, __delta_4575_local_4795, __ok_4586_local_4798, finch_size(G, 0), finch_size(G, 1))
        __delta_4575_local_4795 = glam_release!(__delta_4575_local_4795, glam_args)
        __ok_4586_local_4798 = glam_release!(__ok_4586_local_4798, glam_args)
        _ok_4586 = glam_release!(_ok_4586, glam_args)
        if _condition_4606[]
            _condition_4606 = glam_release!(_condition_4606, glam_args)
            _bucket_4587 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_4588 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_4594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (_D_bucket_4577, _bucket_4587, _condition_4594, _delta_4575, _start_4576, D, G, ) = kernel_e0f9a01389424bfb8b1025f2fe5ce938(_D_bucket_4577, _delta_4575, _start_4576, D, G, _bucket_4587, _remaining_4588, _condition_4594)
            _remaining_4588 = glam_release!(_remaining_4588, glam_args)
            _init_arg_4629 = glam_size(_D_bucket_4577, 0)
            _init_arg_4630 = glam_size(_D_bucket_4577, 1)
            _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
            _active_4622 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4629[]) * Int(_init_arg_4630[]))), Int(_init_arg_4630[])), Int(_init_arg_4629[])))
            _init_arg_4629 = glam_release!(_init_arg_4629, glam_args)
            _init_arg_4630 = glam_release!(_init_arg_4630, glam_args)
            __active_4622_nnz_count_4653 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_4622_nnz_count_4653 = glam_release!(__active_4622_nnz_count_4653, glam_args)
            _init_arg_4650 = glam_size(_active_4622, 0)
            _init_arg_4651 = glam_size(_active_4622, 1)
            __active_4622_alt_4649 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4650[]) * Int(_init_arg_4651[]))), Int(_init_arg_4651[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4650[]) + 1)), zeros(Bool, Int(_init_arg_4650[]) * Int(_init_arg_4651[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4650[])))
            _init_arg_4650 = glam_release!(_init_arg_4650, glam_args)
            _init_arg_4651 = glam_release!(_init_arg_4651, glam_args)
            while _condition_4594[]
                _condition_4594 = glam_release!(_condition_4594, glam_args)
                _lo_4589 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_4590 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_4609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_4622_alt_4649, _active_4622, _bucket_4587, _changed_4609, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_b89af2e06a3e466fac00e14386791a4c(_start_4576, _bucket_4587, _delta_4575, __active_4622_alt_4649, _active_4622, D, G, _lo_4589, _hi_4590, _changed_4609)
                while _changed_4609[]
                    _changed_4609 = glam_release!(_changed_4609, glam_args)
                    _D_prev_4610 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_reached_4591 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                    _changed_4609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_4622_in_dense_4652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __lo_4589_local_4941 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_4590_local_4944 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_4609_local_4947 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _active_4622, _bucket_4587, _changed_4609, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_301be627ac294e07ae8efbd3aa2e64d3(D, _lo_4589, _hi_4590, G, __active_4622_alt_4649, _active_4622, _bucket_4587, _delta_4575, _start_4576, _D_prev_4610, _D_bucket_4577, _D_reached_4591, _changed_4609, __active_4622_in_dense_4652, __lo_4589_local_4941, __hi_4590_local_4944, __changed_4609_local_4947, finch_size(D, 0), finch_size(D, 1))
                    __changed_4609_local_4947 = glam_release!(__changed_4609_local_4947, glam_args)
                    __hi_4590_local_4944 = glam_release!(__hi_4590_local_4944, glam_args)
                    __lo_4589_local_4941 = glam_release!(__lo_4589_local_4941, glam_args)
                    _D_prev_4610 = glam_release!(_D_prev_4610, glam_args)
                    _D_reached_4591 = glam_release!(_D_reached_4591, glam_args)
                    while _changed_4609[]
                        _changed_4609 = glam_release!(_changed_4609, glam_args)
                        _D_prev_4610 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_4589_local_5032 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_4590_local_5035 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_4577_prev_4621, __active_4622_alt_4649, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_aa0d8b6f83924cfdb28ab2e81e8c4ed1(D, _lo_4589, _hi_4590, __D_bucket_4577_prev_4621, __active_4622_alt_4649, _active_4622, _bucket_4587, _delta_4575, _start_4576, G, _D_prev_4610, _D_bucket_4577, __lo_4589_local_5032, __hi_4590_local_5035, finch_size(D, 0), finch_size(D, 1))
                        __active_4622_in_dense_4652 = glam_release!(__active_4622_in_dense_4652, glam_args)
                        __hi_4590_local_5035 = glam_release!(__hi_4590_local_5035, glam_args)
                        __lo_4589_local_5032 = glam_release!(__lo_4589_local_5032, glam_args)
                        __active_4622_size_4655 = glam_size(_active_4622, 0)
                        __active_4622_size_4656 = glam_size(_active_4622, 1)
                        __D_bucket_4577_stored_4657 = glam_dimension_size(_D_bucket_4577, 0)
                        __D_bucket_4577_stored_4658 = glam_dimension_size(_D_bucket_4577, 1)
                        __active_4622_est_4659 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_4622_use_dense_4654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_use_dense_4654, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_1a1cc9fdd5cc440697a352a08c14ad0c(__D_bucket_4577_stored_4657, __D_bucket_4577_stored_4658, __active_4622_size_4655, __active_4622_size_4656, __D_bucket_4577_prev_4621, __active_4622_alt_4649, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_est_4659, __active_4622_use_dense_4654)
                        __D_bucket_4577_stored_4657 = glam_release!(__D_bucket_4577_stored_4657, glam_args)
                        __D_bucket_4577_stored_4658 = glam_release!(__D_bucket_4577_stored_4658, glam_args)
                        __active_4622_est_4659 = glam_release!(__active_4622_est_4659, glam_args)
                        __active_4622_size_4655 = glam_release!(__active_4622_size_4655, glam_args)
                        __active_4622_size_4656 = glam_release!(__active_4622_size_4656, glam_args)
                        if __active_4622_use_dense_4654[]
                            _active_4622 = glam_release!(_active_4622, glam_args)
                            _active_4622 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_4577_prev_4621, 0), finch_size(__D_bucket_4577_prev_4621, 1), ))
                            __active_4622_nnz_count_4653 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_4622_nnz_count_4653_local_5156 = Finch.Scalar{0, Int64}(0)
                            (__active_4622_alt_4649, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_nnz_count_4653, ) = kernel_db8d1f3ca56e4b57afd1665a5b1775dc(__D_bucket_4577_prev_4621, _D_bucket_4577, __active_4622_alt_4649, _D_prev_4610, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, _active_4622, __active_4622_nnz_count_4653, ___active_4622_nnz_count_4653_local_5156, finch_size(__D_bucket_4577_prev_4621, 0), finch_size(__D_bucket_4577_prev_4621, 1))
                            ___active_4622_nnz_count_4653_local_5156 = glam_release!(___active_4622_nnz_count_4653_local_5156, glam_args)
                            __D_bucket_4577_prev_4621 = glam_release!(__D_bucket_4577_prev_4621, glam_args)
                            __active_4622_use_dense_4654 = glam_release!(__active_4622_use_dense_4654, glam_args)
                            __active_4622_stored_4660 = glam_nnz(_active_4622, __active_4622_nnz_count_4653, 0)
                            __active_4622_stored_4661 = glam_nnz(_active_4622, __active_4622_nnz_count_4653, 1)
                            __active_4622_nnz_count_4653 = glam_release!(__active_4622_nnz_count_4653, glam_args)
                            __active_4622_size_4662 = glam_size(_active_4622, 0)
                            __active_4622_size_4663 = glam_size(_active_4622, 1)
                            __active_4622_use_dense_4654 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_4622_to_sparse_4664 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_4622_alt_4649, __active_4622_to_sparse_4664, __active_4622_use_dense_4654, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_370aa9ef199e4e8f8b4ddd14f6aacef1(__active_4622_stored_4660, __active_4622_stored_4661, __active_4622_size_4662, __active_4622_size_4663, __active_4622_alt_4649, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_use_dense_4654, __active_4622_to_sparse_4664)
                            __active_4622_size_4662 = glam_release!(__active_4622_size_4662, glam_args)
                            __active_4622_size_4663 = glam_release!(__active_4622_size_4663, glam_args)
                            __active_4622_stored_4660 = glam_release!(__active_4622_stored_4660, glam_args)
                            __active_4622_stored_4661 = glam_release!(__active_4622_stored_4661, glam_args)
                            if __active_4622_to_sparse_4664[]
                                __active_4622_to_sparse_4664 = glam_release!(__active_4622_to_sparse_4664, glam_args)
                                __active_4622_alt_4649 = glam_release!(__active_4622_alt_4649, glam_args)
                                __active_4622_alt_4649 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4622, 0), finch_size(_active_4622, 1), ))
                                (__active_4622_alt_4649, __active_4622_use_dense_4654, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_a3ebfdcdf500463aaa2c2db8ccbc0158(_active_4622, __active_4622_use_dense_4654, _D_bucket_4577, _D_prev_4610, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_alt_4649, finch_size(_active_4622, 0), finch_size(_active_4622, 1))
                            else
                                __active_4622_to_sparse_4664 = glam_release!(__active_4622_to_sparse_4664, glam_args)
                            end
                        else
                            __active_4622_alt_4649 = glam_release!(__active_4622_alt_4649, glam_args)
                            __active_4622_alt_4649 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_4577_prev_4621, 0), finch_size(__D_bucket_4577_prev_4621, 1), ))
                            (__active_4622_alt_4649, __active_4622_use_dense_4654, _D_bucket_4577, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_fa6b0805814f4f56acd32ad980c92bf8(__D_bucket_4577_prev_4621, _D_bucket_4577, __active_4622_use_dense_4654, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_alt_4649, finch_size(__D_bucket_4577_prev_4621, 0), finch_size(__D_bucket_4577_prev_4621, 1))
                            __D_bucket_4577_prev_4621 = glam_release!(__D_bucket_4577_prev_4621, glam_args)
                        end
                        __active_4622_in_dense_4652 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_bucket_4577_prev_4621 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                        (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, __active_4622_use_dense_4654, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_f967893cd6f8432a8f92d2dcc0d25b87(__active_4622_use_dense_4654, _D_bucket_4577, __active_4622_alt_4649, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, __active_4622_in_dense_4652, __D_bucket_4577_prev_4621, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                        _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                        if __active_4622_use_dense_4654[]
                            __active_4622_use_dense_4654 = glam_release!(__active_4622_use_dense_4654, glam_args)
                            _D_reached_4591 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4622, 0), finch_size(G, 1), ))
                            (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _D_prev_4610, _D_reached_4591, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_0e8966e39150447ca4269a2c04fba7d7(_active_4622, G, __D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _D_prev_4610, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, _D_reached_4591, finch_size(_active_4622, 0), finch_size(_active_4622, 1), finch_size(G, 1))
                        else
                            __active_4622_use_dense_4654 = glam_release!(__active_4622_use_dense_4654, glam_args)
                            _D_reached_4591 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_4622_alt_4649, 0), finch_size(G, 1), ))
                            (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _D_prev_4610, _D_reached_4591, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_24c358845c784d9b9699754c6aec4b46(__active_4622_alt_4649, G, __D_bucket_4577_prev_4621, __active_4622_in_dense_4652, _D_prev_4610, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, _D_reached_4591, finch_size(__active_4622_alt_4649, 0), finch_size(__active_4622_alt_4649, 1), finch_size(G, 1))
                        end
                        _changed_4609 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_4609_local_5461 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _active_4622, _bucket_4587, _changed_4609, _delta_4575, _hi_4590, _lo_4589, _start_4576, D, G, ) = kernel_e016bfa2f547400a9e9069e645f46ea4(D, _D_reached_4591, _D_prev_4610, __D_bucket_4577_prev_4621, __active_4622_alt_4649, __active_4622_in_dense_4652, _active_4622, _bucket_4587, _delta_4575, _hi_4590, _lo_4589, _start_4576, G, _changed_4609, __changed_4609_local_5461, finch_size(D, 0), finch_size(D, 1))
                        __changed_4609_local_5461 = glam_release!(__changed_4609_local_5461, glam_args)
                        _D_prev_4610 = glam_release!(_D_prev_4610, glam_args)
                        _D_reached_4591 = glam_release!(_D_reached_4591, glam_args)
                    end
                    _changed_4609 = glam_release!(_changed_4609, glam_args)
                    __active_4622_in_alt_4665 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_4622_alt_4649, __active_4622_in_alt_4665, _active_4622, _bucket_4587, _delta_4575, _start_4576, D, G, ) = kernel_32eb120900cf4f05ae48b2e296724447(__active_4622_in_dense_4652, __active_4622_alt_4649, _active_4622, _bucket_4587, _delta_4575, _start_4576, D, G, __active_4622_in_alt_4665)
                    __D_bucket_4577_prev_4621 = glam_release!(__D_bucket_4577_prev_4621, glam_args)
                    __active_4622_in_dense_4652 = glam_release!(__active_4622_in_dense_4652, glam_args)
                    _hi_4590 = glam_release!(_hi_4590, glam_args)
                    _lo_4589 = glam_release!(_lo_4589, glam_args)
                    if __active_4622_in_alt_4665[]
                        __active_4622_in_alt_4665 = glam_release!(__active_4622_in_alt_4665, glam_args)
                        _active_4622 = glam_release!(_active_4622, glam_args)
                        _active_4622 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_4622_alt_4649, 0), finch_size(__active_4622_alt_4649, 1), ))
                        __active_4622_nnz_count_4653 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_4622_nnz_count_4653_local_5490 = Finch.Scalar{0, Int64}(0)
                        (__active_4622_alt_4649, _active_4622, _bucket_4587, _delta_4575, _start_4576, D, G, __active_4622_nnz_count_4653, ) = kernel_c68efdd1ac924a9e81e93ea0915b55cd(__active_4622_alt_4649, _bucket_4587, _delta_4575, _start_4576, D, G, _active_4622, __active_4622_nnz_count_4653, ___active_4622_nnz_count_4653_local_5490, finch_size(__active_4622_alt_4649, 0), finch_size(__active_4622_alt_4649, 1))
                        ___active_4622_nnz_count_4653_local_5490 = glam_release!(___active_4622_nnz_count_4653_local_5490, glam_args)
                        __active_4622_nnz_count_4653 = glam_release!(__active_4622_nnz_count_4653, glam_args)
                    else
                        __active_4622_in_alt_4665 = glam_release!(__active_4622_in_alt_4665, glam_args)
                    end
                    break
                end
                _changed_4609 = glam_release!(_changed_4609, glam_args)
                _remaining_4588 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_4594 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_4587_local_4978 = Finch.Scalar{0, Int64}(0)
                __start_4576_local_4981 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_4575_local_4984 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_4588_local_4987 = Finch.Scalar{0, Int64}(0)
                (__active_4622_alt_4649, _active_4622, _bucket_4587, _condition_4594, _delta_4575, _start_4576, D, G, ) = kernel_84715602bf28484c952766bd26541b75(_bucket_4587, D, _start_4576, _delta_4575, __active_4622_alt_4649, _active_4622, G, _remaining_4588, _condition_4594, __bucket_4587_local_4978, __start_4576_local_4981, __delta_4575_local_4984, __remaining_4588_local_4987, finch_size(D, 0), finch_size(D, 1))
                __bucket_4587_local_4978 = glam_release!(__bucket_4587_local_4978, glam_args)
                __delta_4575_local_4984 = glam_release!(__delta_4575_local_4984, glam_args)
                __remaining_4588_local_4987 = glam_release!(__remaining_4588_local_4987, glam_args)
                __start_4576_local_4981 = glam_release!(__start_4576_local_4981, glam_args)
                _hi_4590 = glam_release!(_hi_4590, glam_args)
                _lo_4589 = glam_release!(_lo_4589, glam_args)
                _remaining_4588 = glam_release!(_remaining_4588, glam_args)
            end
            _condition_4594 = glam_release!(_condition_4594, glam_args)
            __active_4622_alt_4649 = glam_release!(__active_4622_alt_4649, glam_args)
            _active_4622 = glam_release!(_active_4622, glam_args)
            _bucket_4587 = glam_release!(_bucket_4587, glam_args)
            _delta_4575 = glam_release!(_delta_4575, glam_args)
            _start_4576 = glam_release!(_start_4576, glam_args)
        else
            _condition_4606 = glam_release!(_condition_4606, glam_args)
            _G_L_4580 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_4583 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_4595 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _remaining_4596 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
            _condition_4605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __delta_4575_local_4857 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _condition_4605, _delta_4575, _start_4576, D, ) = kernel_a4cf11844bc44b1d869c662dae7b4cb3(_delta_4575, G, _D_bucket_4577, _start_4576, D, _G_L_4580, _G_H_4583, _bucket_4595, _remaining_4596, _condition_4605, __delta_4575_local_4857, finch_size(G, 0), finch_size(G, 1))
            __delta_4575_local_4857 = glam_release!(__delta_4575_local_4857, glam_args)
            _remaining_4596 = glam_release!(_remaining_4596, glam_args)
            while _condition_4605[]
                _condition_4605 = glam_release!(_condition_4605, glam_args)
                _lo_4597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _hi_4598 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (_D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_ffd5a5dd001a473c90b7a4a4be08e100(_start_4576, _bucket_4595, _delta_4575, _D_bucket_4577, _G_H_4583, _G_L_4580, D, _lo_4597, _hi_4598, _changed_4613)
                while _changed_4613[]
                    _changed_4613 = glam_release!(_changed_4613, glam_args)
                    _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                    _D_prev_4614 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                    __lo_4597_local_5555 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_4598_local_5558 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_d12c1056f87c4316ac7a3f3b58f8fbd6(D, _lo_4597, _hi_4598, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _start_4576, _D_prev_4614, _D_bucket_4577, __lo_4597_local_5555, __hi_4598_local_5558, finch_size(D, 0), finch_size(D, 1))
                    __hi_4598_local_5558 = glam_release!(__hi_4598_local_5558, glam_args)
                    __lo_4597_local_5555 = glam_release!(__lo_4597_local_5555, glam_args)
                    _init_arg_4637 = glam_size(_D_bucket_4577, 0)
                    _init_arg_4638 = glam_size(_D_bucket_4577, 1)
                    __D_bucket_4577_prev_4623 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                    (__D_bucket_4577_prev_4623, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _hi_4598, _init_arg_4637, _init_arg_4638, _lo_4597, _start_4576, D, ) = kernel_42a7fd72a5f743d4b9eba1aed797a893(_D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _hi_4598, _init_arg_4637, _init_arg_4638, _lo_4597, _start_4576, D, __D_bucket_4577_prev_4623, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                    _active_4624 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4637[]) * Int(_init_arg_4638[]))), Int(_init_arg_4638[])), Int(_init_arg_4637[])))
                    _init_arg_4637 = glam_release!(_init_arg_4637, glam_args)
                    _init_arg_4638 = glam_release!(_init_arg_4638, glam_args)
                    __active_4624_nnz_count_4670 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_4624_nnz_count_4670 = glam_release!(__active_4624_nnz_count_4670, glam_args)
                    _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_4577, 0), finch_size(_G_L_4580, 1), ))
                    _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __changed_4613_local_5652 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_4577_prev_4623, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_eb3fa494fb8745668af20416e7d8d54e(_D_bucket_4577, _G_L_4580, D, _D_prev_4614, __D_bucket_4577_prev_4623, _G_H_4583, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, _D_reached_4599, _changed_4613, __changed_4613_local_5652, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), finch_size(_G_L_4580, 1))
                    __changed_4613_local_5652 = glam_release!(__changed_4613_local_5652, glam_args)
                    _D_prev_4614 = glam_release!(_D_prev_4614, glam_args)
                    _D_reached_4599 = glam_release!(_D_reached_4599, glam_args)
                    _init_arg_4667 = glam_size(_active_4624, 0)
                    _init_arg_4668 = glam_size(_active_4624, 1)
                    __active_4624_alt_4666 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4667[]) * Int(_init_arg_4668[]))), Int(_init_arg_4668[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4667[]) + 1)), zeros(Bool, Int(_init_arg_4667[]) * Int(_init_arg_4668[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4667[])))
                    _init_arg_4667 = glam_release!(_init_arg_4667, glam_args)
                    _init_arg_4668 = glam_release!(_init_arg_4668, glam_args)
                    __active_4624_in_dense_4669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_5ffc1cf90dcc45fa9795b4dcd9ade136(__D_bucket_4577_prev_4623, __active_4624_alt_4666, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_in_dense_4669)
                    while _changed_4613[]
                        _changed_4613 = glam_release!(_changed_4613, glam_args)
                        _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                        _D_prev_4614 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __lo_4597_local_5743 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_4598_local_5746 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_4577_prev_4623, __active_4624_alt_4666, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_098f0e7b14604e7494fc698992276dd1(D, _lo_4597, _hi_4598, __D_bucket_4577_prev_4623, __active_4624_alt_4666, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _start_4576, _D_prev_4614, _D_bucket_4577, __lo_4597_local_5743, __hi_4598_local_5746, finch_size(D, 0), finch_size(D, 1))
                        __active_4624_in_dense_4669 = glam_release!(__active_4624_in_dense_4669, glam_args)
                        __hi_4598_local_5746 = glam_release!(__hi_4598_local_5746, glam_args)
                        __lo_4597_local_5743 = glam_release!(__lo_4597_local_5743, glam_args)
                        __active_4624_size_4672 = glam_size(_active_4624, 0)
                        __active_4624_size_4673 = glam_size(_active_4624, 1)
                        __D_bucket_4577_stored_4674 = glam_dimension_size(_D_bucket_4577, 0)
                        __D_bucket_4577_stored_4675 = glam_dimension_size(_D_bucket_4577, 1)
                        __active_4624_est_4676 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        __active_4624_use_dense_4671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_3738e9fa317f44e58a63c129fe5897bc(__D_bucket_4577_stored_4674, __D_bucket_4577_stored_4675, __active_4624_size_4672, __active_4624_size_4673, __D_bucket_4577_prev_4623, __active_4624_alt_4666, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_est_4676, __active_4624_use_dense_4671)
                        __D_bucket_4577_stored_4674 = glam_release!(__D_bucket_4577_stored_4674, glam_args)
                        __D_bucket_4577_stored_4675 = glam_release!(__D_bucket_4577_stored_4675, glam_args)
                        __active_4624_est_4676 = glam_release!(__active_4624_est_4676, glam_args)
                        __active_4624_size_4672 = glam_release!(__active_4624_size_4672, glam_args)
                        __active_4624_size_4673 = glam_release!(__active_4624_size_4673, glam_args)
                        if __active_4624_use_dense_4671[]
                            _active_4624 = glam_release!(_active_4624, glam_args)
                            _active_4624 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1), ))
                            __active_4624_nnz_count_4670 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_4624_nnz_count_4670_local_5875 = Finch.Scalar{0, Int64}(0)
                            (__active_4624_alt_4666, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_nnz_count_4670, ) = kernel_f0b4a835ead6482e8cf1d546cb3bd178(__D_bucket_4577_prev_4623, _D_bucket_4577, __active_4624_alt_4666, _D_prev_4614, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _active_4624, __active_4624_nnz_count_4670, ___active_4624_nnz_count_4670_local_5875, finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1))
                            ___active_4624_nnz_count_4670_local_5875 = glam_release!(___active_4624_nnz_count_4670_local_5875, glam_args)
                            __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                            __active_4624_use_dense_4671 = glam_release!(__active_4624_use_dense_4671, glam_args)
                            __active_4624_stored_4677 = glam_nnz(_active_4624, __active_4624_nnz_count_4670, 0)
                            __active_4624_stored_4678 = glam_nnz(_active_4624, __active_4624_nnz_count_4670, 1)
                            __active_4624_nnz_count_4670 = glam_release!(__active_4624_nnz_count_4670, glam_args)
                            __active_4624_size_4679 = glam_size(_active_4624, 0)
                            __active_4624_size_4680 = glam_size(_active_4624, 1)
                            __active_4624_use_dense_4671 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_4624_to_sparse_4681 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__active_4624_alt_4666, __active_4624_to_sparse_4681, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_9a4d33488f874ac89444f7510d4de85f(__active_4624_stored_4677, __active_4624_stored_4678, __active_4624_size_4679, __active_4624_size_4680, __active_4624_alt_4666, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_use_dense_4671, __active_4624_to_sparse_4681)
                            __active_4624_size_4679 = glam_release!(__active_4624_size_4679, glam_args)
                            __active_4624_size_4680 = glam_release!(__active_4624_size_4680, glam_args)
                            __active_4624_stored_4677 = glam_release!(__active_4624_stored_4677, glam_args)
                            __active_4624_stored_4678 = glam_release!(__active_4624_stored_4678, glam_args)
                            if __active_4624_to_sparse_4681[]
                                __active_4624_to_sparse_4681 = glam_release!(__active_4624_to_sparse_4681, glam_args)
                                __active_4624_alt_4666 = glam_release!(__active_4624_alt_4666, glam_args)
                                __active_4624_alt_4666 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4624, 0), finch_size(_active_4624, 1), ))
                                (__active_4624_alt_4666, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_426938f53e2c48b38a0faff6a4c77a53(_active_4624, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_alt_4666, finch_size(_active_4624, 0), finch_size(_active_4624, 1))
                            else
                                __active_4624_to_sparse_4681 = glam_release!(__active_4624_to_sparse_4681, glam_args)
                            end
                        else
                            __active_4624_alt_4666 = glam_release!(__active_4624_alt_4666, glam_args)
                            __active_4624_alt_4666 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1), ))
                            (__active_4624_alt_4666, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_8b1484c47963464b84bfeb61ca4b661a(__D_bucket_4577_prev_4623, _D_bucket_4577, __active_4624_use_dense_4671, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_alt_4666, finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1))
                            __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                        end
                        __active_4624_in_dense_4669 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __D_bucket_4577_prev_4623 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                        (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, __active_4624_use_dense_4671, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_f74ed0a55fad41a5b1434169d93221a3(__active_4624_use_dense_4671, _D_bucket_4577, __active_4624_alt_4666, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_in_dense_4669, __D_bucket_4577_prev_4623, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                        if __active_4624_use_dense_4671[]
                            __active_4624_use_dense_4671 = glam_release!(__active_4624_use_dense_4671, glam_args)
                            _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4624, 0), finch_size(_G_L_4580, 1), ))
                            (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _D_prev_4614, _D_reached_4599, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_6cb66fb08e0e42deae1ba070d55cd77d(_active_4624, _G_L_4580, __D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _D_prev_4614, _G_H_4583, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _D_reached_4599, finch_size(_active_4624, 0), finch_size(_active_4624, 1), finch_size(_G_L_4580, 1))
                        else
                            __active_4624_use_dense_4671 = glam_release!(__active_4624_use_dense_4671, glam_args)
                            _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_4624_alt_4666, 0), finch_size(_G_L_4580, 1), ))
                            (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _D_prev_4614, _D_reached_4599, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_a892e478342f44c185ddd455a747ec26(__active_4624_alt_4666, _G_L_4580, __D_bucket_4577_prev_4623, __active_4624_in_dense_4669, _D_bucket_4577, _D_prev_4614, _G_H_4583, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _D_reached_4599, finch_size(__active_4624_alt_4666, 0), finch_size(__active_4624_alt_4666, 1), finch_size(_G_L_4580, 1))
                        end
                        _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __changed_4613_local_6220 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_b336fd9e189143fe94178db627cd1d37(D, _D_reached_4599, _D_prev_4614, __D_bucket_4577_prev_4623, __active_4624_alt_4666, __active_4624_in_dense_4669, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, _changed_4613, __changed_4613_local_6220, finch_size(D, 0), finch_size(D, 1))
                        __changed_4613_local_6220 = glam_release!(__changed_4613_local_6220, glam_args)
                        _D_prev_4614 = glam_release!(_D_prev_4614, glam_args)
                        _D_reached_4599 = glam_release!(_D_reached_4599, glam_args)
                    end
                    _changed_4613 = glam_release!(_changed_4613, glam_args)
                    __active_4624_in_alt_4682 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_4624_in_alt_4682, _D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_30f1ac722ac74f6f9ddfbe73338201e6(__active_4624_in_dense_4669, _D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _start_4576, D, __active_4624_in_alt_4682)
                    __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                    __active_4624_alt_4666 = glam_release!(__active_4624_alt_4666, glam_args)
                    __active_4624_in_dense_4669 = glam_release!(__active_4624_in_dense_4669, glam_args)
                    _active_4624 = glam_release!(_active_4624, glam_args)
                    _hi_4598 = glam_release!(_hi_4598, glam_args)
                    _lo_4597 = glam_release!(_lo_4597, glam_args)
                    if __active_4624_in_alt_4682[]
                        __active_4624_in_alt_4682 = glam_release!(__active_4624_in_alt_4682, glam_args)
                    else
                        __active_4624_in_alt_4682 = glam_release!(__active_4624_in_alt_4682, glam_args)
                    end
                    break
                end
                _changed_4613 = glam_release!(_changed_4613, glam_args)
                _init_arg_4641 = glam_size(_D_bucket_4577, 0)
                _hi_4598 = glam_release!(_hi_4598, glam_args)
                _lo_4597 = glam_release!(_lo_4597, glam_args)
                _init_arg_4642 = glam_size(_D_bucket_4577, 1)
                __D_bucket_4577_prev_4625 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                (__D_bucket_4577_prev_4625, _D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _init_arg_4641, _init_arg_4642, _start_4576, D, ) = kernel_68a50fd62a0243be9affb7c9df8dedd6(_D_bucket_4577, _G_H_4583, _G_L_4580, _bucket_4595, _delta_4575, _init_arg_4641, _init_arg_4642, _start_4576, D, __D_bucket_4577_prev_4625, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                _active_4626 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4641[]) * Int(_init_arg_4642[]))), Int(_init_arg_4642[])), Int(_init_arg_4641[])))
                __active_4626_nnz_count_4703 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_4626_nnz_count_4703 = glam_release!(__active_4626_nnz_count_4703, glam_args)
                _D_reached_heavy_4602 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_bucket_4577, 0), finch_size(_G_H_4583, 1), ))
                _remaining_4596 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                _condition_4605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __bucket_4595_local_6304 = Finch.Scalar{0, Int64}(0)
                __start_4576_local_6307 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_4575_local_6310 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_4596_local_6313 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_4577_prev_4625, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4626, _bucket_4595, _condition_4605, _delta_4575, _init_arg_4641, _init_arg_4642, _start_4576, D, ) = kernel_0bdf06ef2be0479a8ee6a1dc032341df(_D_bucket_4577, _G_H_4583, D, _bucket_4595, _start_4576, _delta_4575, __D_bucket_4577_prev_4625, _G_L_4580, _active_4626, _init_arg_4641, _init_arg_4642, _D_reached_heavy_4602, _remaining_4596, _condition_4605, __bucket_4595_local_6304, __start_4576_local_6307, __delta_4575_local_6310, __remaining_4596_local_6313, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), finch_size(_G_H_4583, 1))
                __bucket_4595_local_6304 = glam_release!(__bucket_4595_local_6304, glam_args)
                __delta_4575_local_6310 = glam_release!(__delta_4575_local_6310, glam_args)
                __remaining_4596_local_6313 = glam_release!(__remaining_4596_local_6313, glam_args)
                __start_4576_local_6307 = glam_release!(__start_4576_local_6307, glam_args)
                _D_reached_heavy_4602 = glam_release!(_D_reached_heavy_4602, glam_args)
                _remaining_4596 = glam_release!(_remaining_4596, glam_args)
                _active_4624 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4641[]) * Int(_init_arg_4642[]))), Int(_init_arg_4642[])), Int(_init_arg_4641[])))
                _init_arg_4641 = glam_release!(_init_arg_4641, glam_args)
                _init_arg_4642 = glam_release!(_init_arg_4642, glam_args)
                __active_4624_nnz_count_4670 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_4624_nnz_count_4670 = glam_release!(__active_4624_nnz_count_4670, glam_args)
                _init_arg_4700 = glam_size(_active_4626, 0)
                _init_arg_4701 = glam_size(_active_4626, 1)
                __active_4626_alt_4699 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4700[]) * Int(_init_arg_4701[]))), Int(_init_arg_4701[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4700[]) + 1)), zeros(Bool, Int(_init_arg_4700[]) * Int(_init_arg_4701[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4700[])))
                _init_arg_4700 = glam_release!(_init_arg_4700, glam_args)
                _init_arg_4701 = glam_release!(_init_arg_4701, glam_args)
                __active_4626_in_dense_4702 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_bucket_4577_prev_4625, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _condition_4605, _delta_4575, _start_4576, D, ) = kernel_cc805d757ac746f0b8b575083d673437(__D_bucket_4577_prev_4625, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _condition_4605, _delta_4575, _start_4576, D, __active_4626_in_dense_4702)
                _init_arg_4684 = glam_size(_active_4624, 0)
                _init_arg_4685 = glam_size(_active_4624, 1)
                __active_4624_alt_4683 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4684[]) * Int(_init_arg_4685[]))), Int(_init_arg_4685[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4684[]) + 1)), zeros(Bool, Int(_init_arg_4684[]) * Int(_init_arg_4685[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4684[])))
                _init_arg_4684 = glam_release!(_init_arg_4684, glam_args)
                _init_arg_4685 = glam_release!(_init_arg_4685, glam_args)
                while _condition_4605[]
                    _condition_4605 = glam_release!(_condition_4605, glam_args)
                    _lo_4597 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _hi_4598 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_6a5261c5b18e414d990c0248165d0e75(_start_4576, _bucket_4595, _delta_4575, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, D, _lo_4597, _hi_4598, _changed_4613)
                    __active_4626_in_dense_4702 = glam_release!(__active_4626_in_dense_4702, glam_args)
                    while _changed_4613[]
                        _changed_4613 = glam_release!(_changed_4613, glam_args)
                        _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                        _D_prev_4614 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        __D_bucket_4577_prev_4623 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                        _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                        _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_4624_in_dense_4686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __lo_4597_local_6489 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_4598_local_6492 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_4613_local_6495 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_21b4f0ae44b2428f9103ac6e84967762(D, _lo_4597, _hi_4598, _G_L_4580, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _G_H_4583, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, _D_prev_4614, _D_bucket_4577, __D_bucket_4577_prev_4623, _D_reached_4599, _changed_4613, __active_4624_in_dense_4686, __lo_4597_local_6489, __hi_4598_local_6492, __changed_4613_local_6495, finch_size(D, 0), finch_size(D, 1))
                        __changed_4613_local_6495 = glam_release!(__changed_4613_local_6495, glam_args)
                        __hi_4598_local_6492 = glam_release!(__hi_4598_local_6492, glam_args)
                        __lo_4597_local_6489 = glam_release!(__lo_4597_local_6489, glam_args)
                        _D_prev_4614 = glam_release!(_D_prev_4614, glam_args)
                        _D_reached_4599 = glam_release!(_D_reached_4599, glam_args)
                        while _changed_4613[]
                            _changed_4613 = glam_release!(_changed_4613, glam_args)
                            _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                            _D_prev_4614 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            _D_bucket_4577 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                            __lo_4597_local_6556 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_4598_local_6559 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_439cc810d8764ecbbc3565a34e18a09a(D, _lo_4597, _hi_4598, __D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, _D_prev_4614, _D_bucket_4577, __lo_4597_local_6556, __hi_4598_local_6559, finch_size(D, 0), finch_size(D, 1))
                            __active_4624_in_dense_4686 = glam_release!(__active_4624_in_dense_4686, glam_args)
                            __hi_4598_local_6559 = glam_release!(__hi_4598_local_6559, glam_args)
                            __lo_4597_local_6556 = glam_release!(__lo_4597_local_6556, glam_args)
                            __active_4624_size_4688 = glam_size(_active_4624, 0)
                            __active_4624_size_4689 = glam_size(_active_4624, 1)
                            __D_bucket_4577_stored_4690 = glam_dimension_size(_D_bucket_4577, 0)
                            __D_bucket_4577_stored_4691 = glam_dimension_size(_D_bucket_4577, 1)
                            __active_4624_est_4692 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_4624_use_dense_4687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_dcb0447862c246429a1d2facd81de615(__D_bucket_4577_stored_4690, __D_bucket_4577_stored_4691, __active_4624_size_4688, __active_4624_size_4689, __D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_est_4692, __active_4624_use_dense_4687)
                            __D_bucket_4577_stored_4690 = glam_release!(__D_bucket_4577_stored_4690, glam_args)
                            __D_bucket_4577_stored_4691 = glam_release!(__D_bucket_4577_stored_4691, glam_args)
                            __active_4624_est_4692 = glam_release!(__active_4624_est_4692, glam_args)
                            __active_4624_size_4688 = glam_release!(__active_4624_size_4688, glam_args)
                            __active_4624_size_4689 = glam_release!(__active_4624_size_4689, glam_args)
                            if __active_4624_use_dense_4687[]
                                _active_4624 = glam_release!(_active_4624, glam_args)
                                _active_4624 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1), ))
                                __active_4624_nnz_count_4670 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                                ___active_4624_nnz_count_4670_local_6732 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_nnz_count_4670, ) = kernel_1e46b91888ac4be6bc03c3375273cd93(__D_bucket_4577_prev_4623, _D_bucket_4577, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _active_4624, __active_4624_nnz_count_4670, ___active_4624_nnz_count_4670_local_6732, finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1))
                                ___active_4624_nnz_count_4670_local_6732 = glam_release!(___active_4624_nnz_count_4670_local_6732, glam_args)
                                __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                                __active_4624_use_dense_4687 = glam_release!(__active_4624_use_dense_4687, glam_args)
                                __active_4624_stored_4693 = glam_nnz(_active_4624, __active_4624_nnz_count_4670, 0)
                                __active_4624_stored_4694 = glam_nnz(_active_4624, __active_4624_nnz_count_4670, 1)
                                __active_4624_nnz_count_4670 = glam_release!(__active_4624_nnz_count_4670, glam_args)
                                __active_4624_size_4695 = glam_size(_active_4624, 0)
                                __active_4624_size_4696 = glam_size(_active_4624, 1)
                                __active_4624_use_dense_4687 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                __active_4624_to_sparse_4697 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                                (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_to_sparse_4697, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_9ebd02703413416594ebc72e0bc28ca4(__active_4624_stored_4693, __active_4624_stored_4694, __active_4624_size_4695, __active_4624_size_4696, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_use_dense_4687, __active_4624_to_sparse_4697)
                                __active_4624_size_4695 = glam_release!(__active_4624_size_4695, glam_args)
                                __active_4624_size_4696 = glam_release!(__active_4624_size_4696, glam_args)
                                __active_4624_stored_4693 = glam_release!(__active_4624_stored_4693, glam_args)
                                __active_4624_stored_4694 = glam_release!(__active_4624_stored_4694, glam_args)
                                if __active_4624_to_sparse_4697[]
                                    __active_4624_to_sparse_4697 = glam_release!(__active_4624_to_sparse_4697, glam_args)
                                    __active_4624_alt_4683 = glam_release!(__active_4624_alt_4683, glam_args)
                                    __active_4624_alt_4683 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4624, 0), finch_size(_active_4624, 1), ))
                                    (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_7c6e78fac0194fc294e251ac0ac2e6db(_active_4624, __D_bucket_4577_prev_4625, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_alt_4683, finch_size(_active_4624, 0), finch_size(_active_4624, 1))
                                else
                                    __active_4624_to_sparse_4697 = glam_release!(__active_4624_to_sparse_4697, glam_args)
                                end
                            else
                                __active_4624_alt_4683 = glam_release!(__active_4624_alt_4683, glam_args)
                                __active_4624_alt_4683 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1), ))
                                (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_f42ce966bcd24e619cad26c566267405(__D_bucket_4577_prev_4623, _D_bucket_4577, __D_bucket_4577_prev_4625, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_alt_4683, finch_size(__D_bucket_4577_prev_4623, 0), finch_size(__D_bucket_4577_prev_4623, 1))
                                __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                            end
                            __active_4624_in_dense_4686 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __D_bucket_4577_prev_4623 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                            (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4624_use_dense_4687, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_d8b2e2dc3fdc405380caf51369a26583(__active_4624_use_dense_4687, _D_bucket_4577, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_prev_4614, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, __active_4624_in_dense_4686, __D_bucket_4577_prev_4623, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                            if __active_4624_use_dense_4687[]
                                __active_4624_use_dense_4687 = glam_release!(__active_4624_use_dense_4687, glam_args)
                                _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4624, 0), finch_size(_G_L_4580, 1), ))
                                (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _D_reached_4599, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_ebda8ffdb4ad4b5796dabbebdbf71a3a(_active_4624, _G_L_4580, __D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _D_reached_4599, finch_size(_active_4624, 0), finch_size(_active_4624, 1), finch_size(_G_L_4580, 1))
                            else
                                __active_4624_use_dense_4687 = glam_release!(__active_4624_use_dense_4687, glam_args)
                                _D_reached_4599 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_4624_alt_4683, 0), finch_size(_G_L_4580, 1), ))
                                (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _D_reached_4599, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_9fe1241be0ef437397ae1e0ca24f7933(__active_4624_alt_4683, _G_L_4580, __D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _D_prev_4614, _G_H_4583, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, _D_reached_4599, finch_size(__active_4624_alt_4683, 0), finch_size(__active_4624_alt_4683, 1), finch_size(_G_L_4580, 1))
                            end
                            _changed_4613 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __changed_4613_local_7161 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _changed_4613, _delta_4575, _hi_4598, _lo_4597, _start_4576, D, ) = kernel_a18306ca159d4fba9f78729d91124db3(D, _D_reached_4599, _D_prev_4614, __D_bucket_4577_prev_4623, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_dense_4686, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _hi_4598, _lo_4597, _start_4576, _changed_4613, __changed_4613_local_7161, finch_size(D, 0), finch_size(D, 1))
                            __changed_4613_local_7161 = glam_release!(__changed_4613_local_7161, glam_args)
                            _D_prev_4614 = glam_release!(_D_prev_4614, glam_args)
                            _D_reached_4599 = glam_release!(_D_reached_4599, glam_args)
                        end
                        _changed_4613 = glam_release!(_changed_4613, glam_args)
                        __active_4624_in_alt_4698 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4624_in_alt_4698, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_ba72e799d6264b3b8082546d15fd364d(__active_4624_in_dense_4686, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4624_in_alt_4698)
                        __D_bucket_4577_prev_4623 = glam_release!(__D_bucket_4577_prev_4623, glam_args)
                        __active_4624_in_dense_4686 = glam_release!(__active_4624_in_dense_4686, glam_args)
                        _hi_4598 = glam_release!(_hi_4598, glam_args)
                        _lo_4597 = glam_release!(_lo_4597, glam_args)
                        if __active_4624_in_alt_4698[]
                            __active_4624_in_alt_4698 = glam_release!(__active_4624_in_alt_4698, glam_args)
                            _active_4624 = glam_release!(_active_4624, glam_args)
                            _active_4624 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_4624_alt_4683, 0), finch_size(__active_4624_alt_4683, 1), ))
                            __active_4624_nnz_count_4670 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                            ___active_4624_nnz_count_4670_local_7210 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4624_nnz_count_4670, ) = kernel_2cc3e2bc86574a338c6f724b7cb2e6ef(__active_4624_alt_4683, __D_bucket_4577_prev_4625, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, _active_4624, __active_4624_nnz_count_4670, ___active_4624_nnz_count_4670_local_7210, finch_size(__active_4624_alt_4683, 0), finch_size(__active_4624_alt_4683, 1))
                            ___active_4624_nnz_count_4670_local_7210 = glam_release!(___active_4624_nnz_count_4670_local_7210, glam_args)
                            __active_4624_nnz_count_4670 = glam_release!(__active_4624_nnz_count_4670, glam_args)
                        else
                            __active_4624_in_alt_4698 = glam_release!(__active_4624_in_alt_4698, glam_args)
                        end
                        break
                    end
                    _changed_4613 = glam_release!(_changed_4613, glam_args)
                    __active_4626_size_4705 = glam_size(_active_4626, 0)
                    _hi_4598 = glam_release!(_hi_4598, glam_args)
                    _lo_4597 = glam_release!(_lo_4597, glam_args)
                    __active_4626_size_4706 = glam_size(_active_4626, 1)
                    __D_bucket_4577_stored_4707 = glam_dimension_size(_D_bucket_4577, 0)
                    __D_bucket_4577_stored_4708 = glam_dimension_size(_D_bucket_4577, 1)
                    __active_4626_est_4709 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_4626_use_dense_4704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_0500535f38a344d6b2ff7570b22eede1(__D_bucket_4577_stored_4707, __D_bucket_4577_stored_4708, __active_4626_size_4705, __active_4626_size_4706, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_est_4709, __active_4626_use_dense_4704)
                    __D_bucket_4577_stored_4707 = glam_release!(__D_bucket_4577_stored_4707, glam_args)
                    __D_bucket_4577_stored_4708 = glam_release!(__D_bucket_4577_stored_4708, glam_args)
                    __active_4626_est_4709 = glam_release!(__active_4626_est_4709, glam_args)
                    __active_4626_size_4705 = glam_release!(__active_4626_size_4705, glam_args)
                    __active_4626_size_4706 = glam_release!(__active_4626_size_4706, glam_args)
                    if __active_4626_use_dense_4704[]
                        _active_4626 = glam_release!(_active_4626, glam_args)
                        _active_4626 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__D_bucket_4577_prev_4625, 0), finch_size(__D_bucket_4577_prev_4625, 1), ))
                        __active_4626_nnz_count_4703 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                        ___active_4626_nnz_count_4703_local_7313 = Finch.Scalar{0, Int64}(0)
                        (__active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_nnz_count_4703, ) = kernel_ebfd33023aa448dc9f4d0ee3aa9addc1(__D_bucket_4577_prev_4625, _D_bucket_4577, __active_4624_alt_4683, __active_4626_alt_4699, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _start_4576, D, _active_4626, __active_4626_nnz_count_4703, ___active_4626_nnz_count_4703_local_7313, finch_size(__D_bucket_4577_prev_4625, 0), finch_size(__D_bucket_4577_prev_4625, 1))
                        ___active_4626_nnz_count_4703_local_7313 = glam_release!(___active_4626_nnz_count_4703_local_7313, glam_args)
                        __D_bucket_4577_prev_4625 = glam_release!(__D_bucket_4577_prev_4625, glam_args)
                        __active_4626_use_dense_4704 = glam_release!(__active_4626_use_dense_4704, glam_args)
                        __active_4626_stored_4710 = glam_nnz(_active_4626, __active_4626_nnz_count_4703, 0)
                        __active_4626_stored_4711 = glam_nnz(_active_4626, __active_4626_nnz_count_4703, 1)
                        __active_4626_nnz_count_4703 = glam_release!(__active_4626_nnz_count_4703, glam_args)
                        __active_4626_size_4712 = glam_size(_active_4626, 0)
                        __active_4626_size_4713 = glam_size(_active_4626, 1)
                        __active_4626_use_dense_4704 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_4626_to_sparse_4714 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        (__active_4624_alt_4683, __active_4626_alt_4699, __active_4626_to_sparse_4714, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_af1067c456b243be82c07ec0af1625e7(__active_4626_stored_4710, __active_4626_stored_4711, __active_4626_size_4712, __active_4626_size_4713, __active_4624_alt_4683, __active_4626_alt_4699, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_use_dense_4704, __active_4626_to_sparse_4714)
                        __active_4626_size_4712 = glam_release!(__active_4626_size_4712, glam_args)
                        __active_4626_size_4713 = glam_release!(__active_4626_size_4713, glam_args)
                        __active_4626_stored_4710 = glam_release!(__active_4626_stored_4710, glam_args)
                        __active_4626_stored_4711 = glam_release!(__active_4626_stored_4711, glam_args)
                        if __active_4626_to_sparse_4714[]
                            __active_4626_to_sparse_4714 = glam_release!(__active_4626_to_sparse_4714, glam_args)
                            __active_4626_alt_4699 = glam_release!(__active_4626_alt_4699, glam_args)
                            __active_4626_alt_4699 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4626, 0), finch_size(_active_4626, 1), ))
                            (__active_4624_alt_4683, __active_4626_alt_4699, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_2604f99278d44c3683b9f274e91bdd5e(_active_4626, __active_4624_alt_4683, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_alt_4699, finch_size(_active_4626, 0), finch_size(_active_4626, 1))
                        else
                            __active_4626_to_sparse_4714 = glam_release!(__active_4626_to_sparse_4714, glam_args)
                        end
                    else
                        __active_4626_alt_4699 = glam_release!(__active_4626_alt_4699, glam_args)
                        __active_4626_alt_4699 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_4577_prev_4625, 0), finch_size(__D_bucket_4577_prev_4625, 1), ))
                        (__active_4624_alt_4683, __active_4626_alt_4699, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_dfdd4f26fdf647f0ab4bee89da01c5b2(__D_bucket_4577_prev_4625, _D_bucket_4577, __active_4624_alt_4683, __active_4626_use_dense_4704, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_alt_4699, finch_size(__D_bucket_4577_prev_4625, 0), finch_size(__D_bucket_4577_prev_4625, 1))
                        __D_bucket_4577_prev_4625 = glam_release!(__D_bucket_4577_prev_4625, glam_args)
                    end
                    __active_4626_in_dense_4702 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __D_bucket_4577_prev_4625 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1), ))
                    (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, __active_4626_use_dense_4704, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_cc4e68c3721141cab2bb88560ef1bda5(__active_4626_use_dense_4704, _D_bucket_4577, __active_4624_alt_4683, __active_4626_alt_4699, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, __active_4626_in_dense_4702, __D_bucket_4577_prev_4625, finch_size(_D_bucket_4577, 0), finch_size(_D_bucket_4577, 1))
                    if __active_4626_use_dense_4704[]
                        __active_4626_use_dense_4704 = glam_release!(__active_4626_use_dense_4704, glam_args)
                        _D_reached_heavy_4602 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4626, 0), finch_size(_G_H_4583, 1), ))
                        (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _D_reached_heavy_4602, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_9fdf2bf5d713479ba2818114c1e66ca5(_active_4626, _G_H_4583, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _G_L_4580, _active_4624, _bucket_4595, _delta_4575, _start_4576, D, _D_reached_heavy_4602, finch_size(_active_4626, 0), finch_size(_active_4626, 1), finch_size(_G_H_4583, 1))
                    else
                        __active_4626_use_dense_4704 = glam_release!(__active_4626_use_dense_4704, glam_args)
                        _D_reached_heavy_4602 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_4626_alt_4699, 0), finch_size(_G_H_4583, 1), ))
                        (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _D_reached_heavy_4602, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, ) = kernel_3dc191c8f05747afae0de5579f65e25f(__active_4626_alt_4699, _G_H_4583, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_in_dense_4702, _D_bucket_4577, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _delta_4575, _start_4576, D, _D_reached_heavy_4602, finch_size(__active_4626_alt_4699, 0), finch_size(__active_4626_alt_4699, 1), finch_size(_G_H_4583, 1))
                    end
                    _remaining_4596 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    _condition_4605 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __bucket_4595_local_7660 = Finch.Scalar{0, Int64}(0)
                    __start_4576_local_7663 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_4575_local_7666 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_4596_local_7669 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _bucket_4595, _condition_4605, _delta_4575, _start_4576, D, ) = kernel_edbe42c3c47b4b3e9ec158e5dd86cf9b(D, _D_reached_heavy_4602, _bucket_4595, _start_4576, _delta_4575, __D_bucket_4577_prev_4625, __active_4624_alt_4683, __active_4626_alt_4699, __active_4626_in_dense_4702, _D_bucket_4577, _G_H_4583, _G_L_4580, _active_4624, _active_4626, _remaining_4596, _condition_4605, __bucket_4595_local_7660, __start_4576_local_7663, __delta_4575_local_7666, __remaining_4596_local_7669, finch_size(D, 0), finch_size(D, 1))
                    __bucket_4595_local_7660 = glam_release!(__bucket_4595_local_7660, glam_args)
                    __delta_4575_local_7666 = glam_release!(__delta_4575_local_7666, glam_args)
                    __remaining_4596_local_7669 = glam_release!(__remaining_4596_local_7669, glam_args)
                    __start_4576_local_7663 = glam_release!(__start_4576_local_7663, glam_args)
                    _D_reached_heavy_4602 = glam_release!(_D_reached_heavy_4602, glam_args)
                    _remaining_4596 = glam_release!(_remaining_4596, glam_args)
                end
                _condition_4605 = glam_release!(_condition_4605, glam_args)
                __active_4626_in_alt_4715 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_4626_in_alt_4715, D, ) = kernel_068215aa1d274aa6a1a4ee9dc177b7af(__active_4626_in_dense_4702, D, __active_4626_in_alt_4715)
                __D_bucket_4577_prev_4625 = glam_release!(__D_bucket_4577_prev_4625, glam_args)
                __active_4624_alt_4683 = glam_release!(__active_4624_alt_4683, glam_args)
                __active_4626_alt_4699 = glam_release!(__active_4626_alt_4699, glam_args)
                __active_4626_in_dense_4702 = glam_release!(__active_4626_in_dense_4702, glam_args)
                _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
                _G_H_4583 = glam_release!(_G_H_4583, glam_args)
                _G_L_4580 = glam_release!(_G_L_4580, glam_args)
                _active_4624 = glam_release!(_active_4624, glam_args)
                _active_4626 = glam_release!(_active_4626, glam_args)
                _bucket_4595 = glam_release!(_bucket_4595, glam_args)
                _delta_4575 = glam_release!(_delta_4575, glam_args)
                _start_4576 = glam_release!(_start_4576, glam_args)
                if __active_4626_in_alt_4715[]
                    __active_4626_in_alt_4715 = glam_release!(__active_4626_in_alt_4715, glam_args)
                else
                    __active_4626_in_alt_4715 = glam_release!(__active_4626_in_alt_4715, glam_args)
                end
                break
            end
            _condition_4605 = glam_release!(_condition_4605, glam_args)
            _D_bucket_4577 = glam_release!(_D_bucket_4577, glam_args)
            _G_H_4583 = glam_release!(_G_H_4583, glam_args)
            _G_L_4580 = glam_release!(_G_L_4580, glam_args)
            _bucket_4595 = glam_release!(_bucket_4595, glam_args)
            _delta_4575 = glam_release!(_delta_4575, glam_args)
            _start_4576 = glam_release!(_start_4576, glam_args)
        end
    else
        _condition_4608 = glam_release!(_condition_4608, glam_args)
        _init_arg_4619 = glam_size(D, 0)
        _init_arg_4620 = glam_size(D, 1)
        _changed_4617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (_changed_4617, _init_arg_4619, _init_arg_4620, D, G, ) = kernel_63af539e6486457aa391a01d5a48311c(_init_arg_4619, _init_arg_4620, D, G, _changed_4617)
        while _changed_4617[]
            _changed_4617 = glam_release!(_changed_4617, glam_args)
            _D_prev_4627 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            (_D_prev_4627, _init_arg_4619, _init_arg_4620, D, G, ) = kernel_f73acc5603f44c75b75892267475fa24(D, _init_arg_4619, _init_arg_4620, G, _D_prev_4627, finch_size(D, 0), finch_size(D, 1))
            _active_4628 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4619[]) * Int(_init_arg_4620[]))), Int(_init_arg_4620[])), Int(_init_arg_4619[])))
            _init_arg_4619 = glam_release!(_init_arg_4619, glam_args)
            _init_arg_4620 = glam_release!(_init_arg_4620, glam_args)
            __active_4628_nnz_count_4720 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_4628_nnz_count_4720 = glam_release!(__active_4628_nnz_count_4720, glam_args)
            D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
            _changed_4617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            __changed_4617_local_7733 = Finch.Scalar{false, Bool}(false)
            (_D_prev_4627, _active_4628, _changed_4617, D, G, ) = kernel_ca8fb43bc28a4674b48d7cb315cbedc8(D, G, _D_prev_4627, _active_4628, D_new, _changed_4617, __changed_4617_local_7733, finch_size(D, 0), finch_size(D, 1))
            __changed_4617_local_7733 = glam_release!(__changed_4617_local_7733, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_4717 = glam_size(_active_4628, 0)
            _init_arg_4718 = glam_size(_active_4628, 1)
            __active_4628_alt_4716 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_4717[]) * Int(_init_arg_4718[]))), Int(_init_arg_4718[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_4717[]) + 1)), zeros(Bool, Int(_init_arg_4717[]) * Int(_init_arg_4718[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_4717[])))
            _init_arg_4717 = glam_release!(_init_arg_4717, glam_args)
            _init_arg_4718 = glam_release!(_init_arg_4718, glam_args)
            __active_4628_in_dense_4719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_4628_alt_4716, __active_4628_in_dense_4719, _D_prev_4627, _active_4628, _changed_4617, D, G, ) = kernel_400f6693c1f7421d998d99ce31b364a2(__active_4628_alt_4716, _D_prev_4627, _active_4628, _changed_4617, D, G, __active_4628_in_dense_4719)
            while _changed_4617[]
                _changed_4617 = glam_release!(_changed_4617, glam_args)
                __active_4628_size_4722 = glam_size(_active_4628, 0)
                __active_4628_in_dense_4719 = glam_release!(__active_4628_in_dense_4719, glam_args)
                __active_4628_size_4723 = glam_size(_active_4628, 1)
                _D_stored_4724 = glam_dimension_size(D, 0)
                _D_stored_4725 = glam_dimension_size(D, 1)
                __active_4628_est_4726 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_4628_use_dense_4721 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__active_4628_alt_4716, __active_4628_use_dense_4721, _D_prev_4627, _active_4628, D, G, ) = kernel_1547a077916b45d2b9cfc3af1a05988b(_D_stored_4724, _D_stored_4725, __active_4628_size_4722, __active_4628_size_4723, __active_4628_alt_4716, _D_prev_4627, _active_4628, D, G, __active_4628_est_4726, __active_4628_use_dense_4721)
                __active_4628_est_4726 = glam_release!(__active_4628_est_4726, glam_args)
                __active_4628_size_4722 = glam_release!(__active_4628_size_4722, glam_args)
                __active_4628_size_4723 = glam_release!(__active_4628_size_4723, glam_args)
                _D_stored_4724 = glam_release!(_D_stored_4724, glam_args)
                _D_stored_4725 = glam_release!(_D_stored_4725, glam_args)
                if __active_4628_use_dense_4721[]
                    _active_4628 = glam_release!(_active_4628, glam_args)
                    _active_4628 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_D_prev_4627, 0), finch_size(_D_prev_4627, 1), ))
                    __active_4628_nnz_count_4720 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
                    ___active_4628_nnz_count_4720_local_7824 = Finch.Scalar{0, Int64}(0)
                    (__active_4628_alt_4716, _active_4628, D, G, __active_4628_nnz_count_4720, ) = kernel_6da89a8210144589b7521b9551304982(_D_prev_4627, D, __active_4628_alt_4716, G, _active_4628, __active_4628_nnz_count_4720, ___active_4628_nnz_count_4720_local_7824, finch_size(_D_prev_4627, 0), finch_size(_D_prev_4627, 1))
                    ___active_4628_nnz_count_4720_local_7824 = glam_release!(___active_4628_nnz_count_4720_local_7824, glam_args)
                    __active_4628_use_dense_4721 = glam_release!(__active_4628_use_dense_4721, glam_args)
                    _D_prev_4627 = glam_release!(_D_prev_4627, glam_args)
                    __active_4628_stored_4727 = glam_nnz(_active_4628, __active_4628_nnz_count_4720, 0)
                    __active_4628_stored_4728 = glam_nnz(_active_4628, __active_4628_nnz_count_4720, 1)
                    __active_4628_nnz_count_4720 = glam_release!(__active_4628_nnz_count_4720, glam_args)
                    __active_4628_size_4729 = glam_size(_active_4628, 0)
                    __active_4628_size_4730 = glam_size(_active_4628, 1)
                    __active_4628_use_dense_4721 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_4628_to_sparse_4731 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    (__active_4628_alt_4716, __active_4628_to_sparse_4731, __active_4628_use_dense_4721, _active_4628, D, G, ) = kernel_387dc08176864eef978c070c794ac025(__active_4628_stored_4727, __active_4628_stored_4728, __active_4628_size_4729, __active_4628_size_4730, __active_4628_alt_4716, _active_4628, D, G, __active_4628_use_dense_4721, __active_4628_to_sparse_4731)
                    __active_4628_size_4729 = glam_release!(__active_4628_size_4729, glam_args)
                    __active_4628_size_4730 = glam_release!(__active_4628_size_4730, glam_args)
                    __active_4628_stored_4727 = glam_release!(__active_4628_stored_4727, glam_args)
                    __active_4628_stored_4728 = glam_release!(__active_4628_stored_4728, glam_args)
                    if __active_4628_to_sparse_4731[]
                        __active_4628_to_sparse_4731 = glam_release!(__active_4628_to_sparse_4731, glam_args)
                        __active_4628_alt_4716 = glam_release!(__active_4628_alt_4716, glam_args)
                        __active_4628_alt_4716 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_4628, 0), finch_size(_active_4628, 1), ))
                        (__active_4628_alt_4716, __active_4628_use_dense_4721, _active_4628, D, G, ) = kernel_eb55c3b8067d498da17502dd0faffbd1(_active_4628, __active_4628_use_dense_4721, D, G, __active_4628_alt_4716, finch_size(_active_4628, 0), finch_size(_active_4628, 1))
                    else
                        __active_4628_to_sparse_4731 = glam_release!(__active_4628_to_sparse_4731, glam_args)
                    end
                else
                    __active_4628_alt_4716 = glam_release!(__active_4628_alt_4716, glam_args)
                    __active_4628_alt_4716 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_4627, 0), finch_size(_D_prev_4627, 1), ))
                    (__active_4628_alt_4716, __active_4628_use_dense_4721, _active_4628, D, G, ) = kernel_296a560abe594257aa88d611b7b6ac59(_D_prev_4627, D, __active_4628_use_dense_4721, _active_4628, G, __active_4628_alt_4716, finch_size(_D_prev_4627, 0), finch_size(_D_prev_4627, 1))
                    _D_prev_4627 = glam_release!(_D_prev_4627, glam_args)
                end
                __active_4628_in_dense_4719 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _D_prev_4627 = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(D, 0), finch_size(D, 1), ))
                (__active_4628_alt_4716, __active_4628_in_dense_4719, __active_4628_use_dense_4721, _D_prev_4627, _active_4628, D, G, ) = kernel_17fe440a95b04aa88eb4fdcb34181e6d(__active_4628_use_dense_4721, D, __active_4628_alt_4716, _active_4628, G, __active_4628_in_dense_4719, _D_prev_4627, finch_size(D, 0), finch_size(D, 1))
                if __active_4628_use_dense_4721[]
                    __active_4628_use_dense_4721 = glam_release!(__active_4628_use_dense_4721, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(_active_4628, 0), finch_size(G, 1), ))
                    (__active_4628_alt_4716, __active_4628_in_dense_4719, _D_prev_4627, _active_4628, D, D_new, G, ) = kernel_a77cedc447704077b6534892413bec3d(_active_4628, G, __active_4628_alt_4716, __active_4628_in_dense_4719, _D_prev_4627, D, D_new, finch_size(_active_4628, 0), finch_size(_active_4628, 1), finch_size(G, 1))
                else
                    __active_4628_use_dense_4721 = glam_release!(__active_4628_use_dense_4721, glam_args)
                    D_new = glam_acquire(glam_alloc_1, GLAM_POOL_1, (finch_size(__active_4628_alt_4716, 0), finch_size(G, 1), ))
                    (__active_4628_alt_4716, __active_4628_in_dense_4719, _D_prev_4627, _active_4628, D, D_new, G, ) = kernel_3a7a7dde098a425cbab223872935fa57(__active_4628_alt_4716, G, __active_4628_in_dense_4719, _D_prev_4627, _active_4628, D, D_new, finch_size(__active_4628_alt_4716, 0), finch_size(__active_4628_alt_4716, 1), finch_size(G, 1))
                end
                _changed_4617 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __changed_4617_local_8015 = Finch.Scalar{false, Bool}(false)
                (__active_4628_alt_4716, __active_4628_in_dense_4719, _D_prev_4627, _active_4628, _changed_4617, D, G, ) = kernel_22268048134f46bc94c8869d5a758611(D, D_new, _D_prev_4627, __active_4628_alt_4716, __active_4628_in_dense_4719, _active_4628, G, _changed_4617, __changed_4617_local_8015, finch_size(D, 0), finch_size(D, 1))
                __changed_4617_local_8015 = glam_release!(__changed_4617_local_8015, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_4617 = glam_release!(_changed_4617, glam_args)
            __active_4628_in_alt_4732 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__active_4628_in_alt_4732, D, ) = kernel_068215aa1d274aa6a1a4ee9dc177b7af(__active_4628_in_dense_4719, D, __active_4628_in_alt_4732)
            __active_4628_alt_4716 = glam_release!(__active_4628_alt_4716, glam_args)
            __active_4628_in_dense_4719 = glam_release!(__active_4628_in_dense_4719, glam_args)
            _D_prev_4627 = glam_release!(_D_prev_4627, glam_args)
            _active_4628 = glam_release!(_active_4628, glam_args)
            if __active_4628_in_alt_4732[]
                __active_4628_in_alt_4732 = glam_release!(__active_4628_in_alt_4732, glam_args)
            else
                __active_4628_in_alt_4732 = glam_release!(__active_4628_in_alt_4732, glam_args)
            end
            break
        end
        _changed_4617 = glam_release!(_changed_4617, glam_args)
        _init_arg_4619 = glam_release!(_init_arg_4619, glam_args)
        _init_arg_4620 = glam_release!(_init_arg_4620, glam_args)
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
