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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #ok#13459 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13460 :: FiberTensorFType(ElementLevelFType(fv=False)), ##ok#13459_local#13562 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #condition#13460, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(true, Bool[]))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Scalar{true, Bool}(true)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_d11041cb1bec4715b0b2502e255715a7(v0,v1,v2,v3,v4,v5,v7,v8)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##start#13432_local#13577 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64)
# produces: #delta#13431, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = 1
    Finch.@finch_kernel function kernel_3518cd29e08146148a801b5a10e48e56(v0,v1,v2,v3,v4,v5)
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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13441 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13458 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13431_local#13600 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##ok#13441_local#13603 :: LocalScalarFType(_fill_value=StaticFill(np.True_), _element_type=finch.bool)
# produces: #D_bucket#13433, #condition#13458, #delta#13431, #start#13432, D, G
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
    Finch.@finch_kernel function kernel_54900bf80c7b4c2ea88426a269cd1984(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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
# arguments: #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13443 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13448 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13433, #bucket#13442, #condition#13448, #delta#13431, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f674cac87f6646bfb012680edf6f7ba1(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := 0
        v6[] := 1
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= (v6[] > 0)
        return v0,v5,v7,v1,v2,v3,v4
    end
end)

# block kernel 4
# arguments: #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13461 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13471_alt#13488, #active#13471, #bucket#13442, #changed#13461, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_b8c92cdd40b64c878d04c3d39db94476(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v1,v9,v2,v8,v7,v0,v5,v6
    end
end)

# block kernel 5
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13444_local#13728 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13445_local#13731 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13461_local#13734 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_in_dense#13490, #active#13471, #bucket#13442, #changed#13461, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_bc5f515fa60c434fb3ea288c386c348a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13444_local#13807 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13445_local#13810 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = 1
    Finch.@finch_kernel function kernel_17cc800555d145dda9d9463c4ee8d127(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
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
# arguments: ##D_bucket#13433_stored#13494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13471_size#13493 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_est#13495 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13471_use_dense#13492 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_use_dense#13492, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_77cd0c471e1c455fab25221079502e53(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 8
# arguments: ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_nnz_count#13491 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13471_nnz_count#13491_local#13911 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G, ##active#13471_nnz_count#13491
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_f9499260ac0a4dbaaab1268b02027bd8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v22 = 1:v14
            let v23 = v1[v22]
                let v24 = v0[v22]
                    v11[v22] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v24,v23),v23,Inf)
                    v13[] += !isequal(ifelse(!isequal(v24,v23),v23,Inf),Inf)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v1,v3,v11,v4,v5,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 9
# arguments: ##active#13471_stored#13496 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13471_size#13497 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_use_dense#13492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13471_to_sparse#13498 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_to_sparse#13498, ##active#13471_use_dense#13492, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bfb67ffdc7574dc4b4c4867f77c6c5d0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * v1[]))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v15,v14,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 10
# arguments: #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_use_dense#13492 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_use_dense#13492, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_03849748f9d044ad8be12f2b72ab10f3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v21 = 1:v13
            let v22 = v0[v21]
                if !isequal(v22,Inf)
                    v12[v21] <<Finch.initwrite(Inf)>>= v22
                end
            end
        end
        return v1,v12,v2,v3,v4,v0,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 11
# arguments: ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_use_dense#13492 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_use_dense#13492, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_ea4e44170bf54d26b69253f42357166a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v21 = 1:v13
            let v22 = v1[v21]
                let v23 = v0[v21]
                    if !isequal(ifelse(!isequal(v23,v22),v22,Inf),Inf)
                        v12[v21] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v23,v22),v22,Inf)
                    end
                end
            end
        end
        return v0,v12,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 12
# arguments: ##active#13471_use_dense#13492 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_in_dense#13490, ##active#13471_use_dense#13492, #D_bucket#13433, #D_prev#13462, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_31b021643cd343618b202fce3f3d292e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v13,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 13
# arguments: #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_in_dense#13490, #D_prev#13462, #D_reached#13446, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_9e11d983519c4a559a33f987bee6e7cb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v23 = 1:v14
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    v2[v23] := v1[v23]
                end
                if !isequal(v24,Inf)
                    for v25 = 1:v18
                        let v26 = v3[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v13[v25] <<min>>= (v24 + v26)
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
# arguments: ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_in_dense#13490, #D_prev#13462, #D_reached#13446, #active#13471, #bucket#13442, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_3297adad71c743168fe48777f270fba3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v23 = 1:v14
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    v2[v23] := v1[v23]
                end
                if !isequal(v24,Inf)
                    for v25 = 1:v18
                        let v26 = v3[v25,v23]
                            if !isequal((v24 + v26),Inf)
                                v13[v25] <<min>>= (v24 + v26)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13446 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13462 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13470 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False)), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13445 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13444 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13461 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13461_local#14178 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13470, ##active#13471_alt#13488, ##active#13471_in_dense#13490, #active#13471, #bucket#13442, #changed#13461, #delta#13431, #hi#13445, #lo#13444, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = 1
    Finch.@finch_kernel function kernel_532e286c29d44183a458a6f1e6063cf9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##active#13471_in_dense#13490 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13471_in_alt#13499 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13471_alt#13488, ##active#13471_in_alt#13499, #active#13471, #bucket#13442, #delta#13431, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e346f8fe9d4a47ce9f9c525aafa47972(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v8,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 17
# arguments: ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13471_nnz_count#13491 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13471_nnz_count#13491_local#14203 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13471_alt#13488, #active#13471, #bucket#13442, #delta#13431, #start#13432, D, G, ##active#13471_nnz_count#13491
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
    Finch.@finch_kernel function kernel_27d8bb4c9a334717b41295e41545b767(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        v8 .= 0
        for v14 = 1:v9
            let v15 = v0[v14]
                v6[v14] <<Finch.initwrite(Inf)>>= v15
                v8[] += !isequal(v15,Inf)
            end
        end
        v7 .= 0
        v7[] := v8[]
        return v0,v6,v1,v2,v3,v4,v5,v7
    end
end)

# block kernel 18
# arguments: #bucket#13442 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13471_alt#13488 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #active#13471 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13443 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13448 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13442_local#13761 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13432_local#13764 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13431_local#13767 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13443_local#13770 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13471_alt#13488, #active#13471, #bucket#13442, #condition#13448, #delta#13431, #start#13432, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = 1
    Finch.@finch_kernel function kernel_998918c802504e2fac7e0f1f7ed13403(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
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
# arguments: #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##delta#13431_local#13658 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13433, #G_H#13438, #G_L#13435, #bucket#13449, #condition#13457, #delta#13431, #start#13432, D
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
    Finch.@finch_kernel function kernel_8d5c00f59f1f4ce0a756edf1e5f792eb(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13433, #G_H#13438, #G_L#13435, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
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
    Finch.@finch_kernel function kernel_6ab7aabfc11448089b23826fda224295(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := (v0[] + (v1[] * v2[]))
        v8[] := (v0[] + ((v1[] + 1) * v2[]))
        v9[] := true
        return v3,v4,v5,v1,v9,v2,v8,v7,v0,v6
    end
end)

# block kernel 21
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13451_local#14261 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13452_local#14264 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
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
    Finch.@finch_kernel function kernel_69ff88fb1cc34593b99cccaa82f29c81(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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
# arguments: #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13482 :: FiberTensorFType(ElementLevelFType(fv=0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #bucket#13449, #delta#13431, #hi#13452, #init_arg#13482, #lo#13451, #start#13432, D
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
    Finch.@finch_kernel function kernel_141e59dfa1884c1ca7e09d6aff2753f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= Inf
        for v20 = 1:v12
            v11[v20] <<Finch.initwrite(Inf)>>= v0[v20]
        end
        return v11,v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

# block kernel 23
# arguments: #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13464_local#14342 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13472, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_83dba05c52f043038e302768f3fde8db(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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
# arguments: ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_in_dense#13502, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_1ef06a97102d440cb47797e35bf791ba(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13[] := true
        return v0,v1,v13,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 25
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13451_local#14420 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13452_local#14423 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = 1
    Finch.@finch_kernel function kernel_40e7bf77f44e456fa351ae29f16fba09(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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
# arguments: ##D_bucket#13433_stored#13506 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_size#13505 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_est#13507 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_use_dense#13504 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_use_dense#13504, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_e3eacebe3ec54d9d839ea2fdf11ce20e(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(v0[],v1[])
        v16[] := (v15[] > (0.04 * v1[]))
        return v2,v3,v16,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 27
# arguments: ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_nnz_count#13503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13473_nnz_count#13503_local#14533 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D, ##active#13473_nnz_count#13503
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
    Finch.@finch_kernel function kernel_a437a2a91edd4173bea82e538f574e65(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v14 .= 0
        for v25 = 1:v15
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v12[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v27,v26),v26,Inf)
                    v14[] += !isequal(ifelse(!isequal(v27,v26),v26,Inf),Inf)
                end
            end
        end
        v13 .= 0
        v13[] := v14[]
        return v0,v2,v1,v3,v4,v5,v12,v6,v7,v8,v9,v10,v11,v13
    end
end)

# block kernel 28
# arguments: ##active#13473_stored#13508 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_size#13509 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13473_to_sparse#13510 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_to_sparse#13510, ##active#13473_use_dense#13504, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_628c484b2b654357a7c5ed887560e7e0(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := (v0[] > (0.04 * v1[]))
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= !(v15[])
        return v2,v3,v16,v15,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

# block kernel 29
# arguments: #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_use_dense#13504, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_ac6839ff9d634842a1ff7b0451453521(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v13[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v13,v2,v3,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 30
# arguments: ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13504 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_use_dense#13504, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
    Finch.@finch_kernel function kernel_23a8082838c144c3be1e6691c16de1a4(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13 .= Inf
        for v24 = 1:v14
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(ifelse(!isequal(v26,v25),v25,Inf),Inf)
                        v13[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v26,v25),v25,Inf)
                    end
                end
            end
        end
        return v0,v13,v2,v1,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 31
# arguments: ##active#13473_use_dense#13504 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_in_dense#13502, ##active#13473_use_dense#13504, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_3bacbb871472495fac734949a5dbfe22(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v14,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 32
# arguments: #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_in_dense#13502, #D_bucket#13433, #D_prev#13465, #D_reached#13453, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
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
    Finch.@finch_kernel function kernel_781a804be65241d3b7588f9c65a5bdc3(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v19)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v2[v26] := v1[v26]
                end
                if !isequal(v27,Inf)
                    for v28 = 1:v19
                        let v29 = v3[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v14[v28] <<min>>= (v27 + v29)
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
# arguments: ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_in_dense#13502, #D_bucket#13433, #D_prev#13465, #D_reached#13453, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_36dac95160e445f087dfbace9919f079(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v19)
        v14 .= Inf
        for v26 = 1:v15
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v2[v26] := v1[v26]
                end
                if !isequal(v27,Inf)
                    for v28 = 1:v19
                        let v29 = v3[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v14[v28] <<min>>= (v27 + v29)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13500 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13464_local#14831 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13472, ##active#13473_alt#13500, ##active#13473_in_dense#13502, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_8900f10df13a49afaffd1bbac3d435ca(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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
# arguments: ##active#13473_in_dense#13502 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_alt#13511 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13473_in_alt#13511, #D_bucket#13433, #G_H#13438, #G_L#13435, #bucket#13449, #delta#13431, #start#13432, D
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
    Finch.@finch_kernel function kernel_a89d3d6e4cce4bd1955cbfeaaf7e9f1f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= !(v0[])
        return v8,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 36
# arguments: #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #init_arg#13484 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13474, #D_bucket#13433, #G_H#13438, #G_L#13435, #bucket#13449, #delta#13431, #init_arg#13484, #start#13432, D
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
    Finch.@finch_kernel function kernel_66616617f173471c932c392c401f3074(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8 .= Inf
        for v16 = 1:v9
            v8[v16] <<Finch.initwrite(Inf)>>= v0[v16]
        end
        return v8,v0,v1,v2,v3,v4,v5,v6,v7
    end
end)

# block kernel 37
# arguments: #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13484 :: FiberTensorFType(ElementLevelFType(fv=0)), #D_reached_heavy#13455 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13449_local#14899 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13432_local#14902 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13431_local#14905 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13450_local#14908 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13474, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13475, #bucket#13449, #condition#13457, #delta#13431, #init_arg#13484, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v5 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_4b2a8d471f6644b99f6f3239841b2382(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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
# arguments: ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13457 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13475_alt#13523, ##active#13475_in_dense#13525, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #condition#13457, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_471b7b35f3554059b85c46b747f08818(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12[] := true
        return v0,v1,v12,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 39
# arguments: #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cebb62575eb4f3eb8f8861eb5f0be2b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12[] := (v0[] + (v1[] * v2[]))
        v13[] := (v0[] + ((v1[] + 1) * v2[]))
        v14[] := true
        return v3,v4,v5,v6,v7,v8,v9,v10,v1,v14,v2,v13,v12,v0,v11
    end
end)

# block kernel 40
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##lo#13451_local#15054 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13452_local#15057 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##changed#13464_local#15060 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_dense#13514, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_5bd49d7c6f25443aa90237417f110c5a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20,v21,v22)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##lo#13451_local#15110 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##hi#13452_local#15113 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64)
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v2 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = 1
    Finch.@finch_kernel function kernel_af67e328aee04c05bbd211a98adb9f8a(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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
# arguments: ##D_bucket#13433_stored#13517 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_size#13516 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_est#13518 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_use_dense#13515 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_use_dense#13515, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v18 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_bfb46293addf4c60bb9577bfbaaa5b7c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v19,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 43
# arguments: ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_nnz_count#13503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13473_nnz_count#13503_local#15256 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D, ##active#13473_nnz_count#13503
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_0e32049ccc864470896809c366293b05(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v17 .= 0
        for v31 = 1:v18
            let v32 = v1[v31]
                let v33 = v0[v31]
                    v15[v31] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v33,v32),v32,Inf)
                    v17[] += !isequal(ifelse(!isequal(v33,v32),v32,Inf),Inf)
                end
            end
        end
        v16 .= 0
        v16[] := v17[]
        return v0,v2,v3,v4,v1,v5,v6,v7,v15,v8,v9,v10,v11,v12,v13,v14,v16
    end
end)

# block kernel 44
# arguments: ##active#13473_stored#13519 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13473_size#13520 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13515 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13473_to_sparse#13521 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_to_sparse#13521, ##active#13473_use_dense#13515, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_92b36ddae0854541bb74a80697785abe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v19,v18,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

# block kernel 45
# arguments: #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13515 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_use_dense#13515, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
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
    Finch.@finch_kernel function kernel_c9faf4d77f464cd69ee1cc940ee25d39(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v30 = 1:v17
            let v31 = v0[v30]
                if !isequal(v31,Inf)
                    v16[v30] <<Finch.initwrite(Inf)>>= v31
                end
            end
        end
        return v1,v2,v16,v3,v4,v5,v6,v7,v8,v0,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 46
# arguments: ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_use_dense#13515 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_use_dense#13515, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_d39df16b02f24b55b0b255d91353905d(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v30 = 1:v17
            let v31 = v1[v30]
                let v32 = v0[v30]
                    if !isequal(ifelse(!isequal(v32,v31),v31,Inf),Inf)
                        v16[v30] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v32,v31),v31,Inf)
                    end
                end
            end
        end
        return v0,v2,v16,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

# block kernel 47
# arguments: ##active#13473_use_dense#13515 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_dense#13514, ##active#13473_use_dense#13515, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_f1464fe947f14499be62c155a4f31651(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v17,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

# block kernel 48
# arguments: #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_dense#13514, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #D_reached#13453, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_a9606a63827b40999f474bbc955bce5c(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    v2[v32] := v1[v32]
                end
                if !isequal(v33,Inf)
                    for v34 = 1:v22
                        let v35 = v3[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v17[v34] <<min>>= (v33 + v35)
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
# arguments: ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_dense#13514, ##active#13475_alt#13523, #D_bucket#13433, #D_prev#13465, #D_reached#13453, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v13 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v18 = 1
        v22 = 1
    Finch.@finch_kernel function kernel_39082136b6504970813a7b56f97af8f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v22)
        v17 .= Inf
        for v32 = 1:v18
            let v33 = v0[v32]
                if !isequal(v33,Inf)
                    v2[v32] := v1[v32]
                end
                if !isequal(v33,Inf)
                    for v34 = 1:v22
                        let v35 = v3[v34,v32]
                            if !isequal((v33 + v35),Inf)
                                v17[v34] <<min>>= (v33 + v35)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13453 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13465 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13472 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13452 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13464_local#15617 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##D_bucket#13433_prev#13472, ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_dense#13514, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #changed#13464, #delta#13431, #hi#13452, #lo#13451, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v16 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v17 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v18 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v19 = Finch.Scalar{false, Bool}(false)
        v20 = 1
    Finch.@finch_kernel function kernel_0881fab211b447bd9f049d4b96a03ec6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#13473_in_dense#13514 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_in_alt#13522 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13473_in_alt#13522, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_73bcfd0ebe5740618a997373aa39a3ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v13,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 52
# arguments: ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_nnz_count#13503 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13473_nnz_count#13503_local#15658 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D, ##active#13473_nnz_count#13503
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_e0d5fc1071ad418f90893ffc66ed3692(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v25 = 1:v14
            let v26 = v0[v25]
                v11[v25] <<Finch.initwrite(Inf)>>= v26
                v13[] += !isequal(v26,Inf)
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v1,v0,v2,v3,v4,v5,v11,v6,v7,v8,v9,v10,v12
    end
end)

# block kernel 53
# arguments: ##D_bucket#13433_stored#13529 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13475_size#13528 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_est#13530 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13475_use_dense#13527 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_use_dense#13527, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_da128fad526d45c8b9fe7923b6ef38f8(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(v0[],v1[])
        v15[] := (v14[] > (0.04 * v1[]))
        return v2,v3,v4,v15,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 54
# arguments: ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_nnz_count#13526 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13475_nnz_count#13526_local#15742 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D, ##active#13475_nnz_count#13526
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_ed6279d8a7fa4d1c9df74914d78ec2f9(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v11 .= Inf
        v13 .= 0
        for v25 = 1:v14
            let v26 = v1[v25]
                let v27 = v0[v25]
                    v11[v25] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v27,v26),v26,Inf)
                    v13[] += !isequal(ifelse(!isequal(v27,v26),v26,Inf),Inf)
                end
            end
        end
        v12 .= 0
        v12[] := v13[]
        return v0,v2,v3,v1,v4,v5,v6,v11,v7,v8,v9,v10,v12
    end
end)

# block kernel 55
# arguments: ##active#13475_stored#13531 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13475_size#13532 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_use_dense#13527 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13475_to_sparse#13533 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_to_sparse#13533, ##active#13475_use_dense#13527, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v12 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_19756f2fb12845ff98bdbe36eec31dbe(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := (v0[] > (0.04 * v1[]))
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v14[])
        return v2,v3,v4,v15,v14,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

# block kernel 56
# arguments: #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_use_dense#13527 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_use_dense#13527, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_448e0a88ac0e4538ba600e234f0d9cb6(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v24 = 1:v13
            let v25 = v0[v24]
                if !isequal(v25,Inf)
                    v12[v24] <<Finch.initwrite(Inf)>>= v25
                end
            end
        end
        return v1,v2,v12,v3,v4,v5,v6,v7,v0,v8,v9,v10,v11
    end
end)

# block kernel 57
# arguments: ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_use_dense#13527 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_use_dense#13527, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v13 = 1
    Finch.@finch_kernel function kernel_5959bd50f0a74b00b0e953056b24c7ae(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12 .= Inf
        for v24 = 1:v13
            let v25 = v1[v24]
                let v26 = v0[v24]
                    if !isequal(ifelse(!isequal(v26,v25),v25,Inf),Inf)
                        v12[v24] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v26,v25),v25,Inf)
                    end
                end
            end
        end
        return v0,v2,v12,v3,v1,v4,v5,v6,v7,v8,v9,v10,v11
    end
end)

# block kernel 58
# arguments: ##active#13475_use_dense#13527 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_in_dense#13525, ##active#13475_use_dense#13527, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_aeb06283bd264cffb34a038f17c5f0da(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12
    end
end)

# block kernel 59
# arguments: #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13455 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_in_dense#13525, #D_bucket#13433, #D_reached_heavy#13455, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_201b013b2941488f9f030a4a292df243(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v2[v26] := v1[v26]
                end
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v3[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v13[v28] <<min>>= (v27 + v29)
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
# arguments: ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13455 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_in_dense#13525, #D_bucket#13433, #D_reached_heavy#13455, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v10 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v11 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v14 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_02460b7817804fcba0b3ffcf4e7a97af(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v18)
        v13 .= Inf
        for v26 = 1:v14
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v2[v26] := v1[v26]
                end
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v3[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v13[v28] <<min>>= (v27 + v29)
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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13455 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #bucket#13449 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13432 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13431 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13433_prev#13474 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13473_alt#13512 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_alt#13523 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_bucket#13433 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_H#13438 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13435 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13473 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13475 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #remaining#13450 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13457 :: FiberTensorFType(ElementLevelFType(fv=False)), ##bucket#13449_local#16035 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64), ##start#13432_local#16038 :: LocalScalarFType(_fill_value=StaticFill(np.float64(inf)), _element_type=finch.float64), ##delta#13431_local#16041 :: LocalScalarFType(_fill_value=StaticFill(np.float64(0.0)), _element_type=finch.float64), ##remaining#13450_local#16044 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##D_bucket#13433_prev#13474, ##active#13473_alt#13512, ##active#13475_alt#13523, ##active#13475_in_dense#13525, #D_bucket#13433, #G_H#13438, #G_L#13435, #active#13473, #active#13475, #bucket#13449, #condition#13457, #delta#13431, #start#13432, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v3 = Finch.Tensor(Finch.ElementLevel(Inf, Float64[]))
        v4 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v15 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = Finch.Scalar{Inf, Float64}(Inf)
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{0, Int64}(0)
        v20 = 1
    Finch.@finch_kernel function kernel_1cbbeb1b60444df6b3274be129f9309b(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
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
# arguments: ##active#13475_in_dense#13525 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13475_in_alt#13534 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13475_in_alt#13534, D
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_82c1b4172d7f4ffab4670038b6b0e2fe(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

# block kernel 63
# arguments: #init_arg#13469 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13467 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #changed#13467, #init_arg#13469, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_61a1025b390046deb762c3ec72cfbc91(v0,v1,v2,v3)
        v3[] := true
        return v3,v0,v1,v2
    end
end)

# block kernel 64
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13469 :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: #D_prev#13468, #D_prev#13476, #init_arg#13469, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = 1
    Finch.@finch_kernel function kernel_c266aeaca2c84c5aa390edcb9841258a(v0,v1,v2,v3,v4,v5)
        v3 .= Inf
        v4 .= Inf
        for v10 = 1:v5
            let v11 = v0[v10]
                v3[v10] <<Finch.initwrite(Inf)>>= v11
                v4[v10] <<Finch.initwrite(Inf)>>= v11
            end
        end
        return v3,v4,v1,v0,v2
    end
end)

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13467_local#16100 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: #D_prev#13476, #active#13477, #changed#13467, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = 1
    Finch.@finch_kernel function kernel_969dc51d97b9418ab47bc8b6d111de0f(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        for v15 = 1:v8
            let v16 = v0[v15]
                if !isequal(v16,Inf)
                    for v17 = 1:v8
                        v5[v17] <<min>>= (v16 + v1[v17,v15])
                    end
                end
            end
        end
        for v18 = 1:v8
            v0[v18] <<min>>= v5[v18]
        end
        v7 .= false
        for v19 = 1:v8
            v7[] |= !isequal(v0[v19],v2[v19])
        end
        v6 .= false
        v6[] := v7[]
        return v3,v4,v6,v0,v1
    end
end)

# block kernel 66
# arguments: ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13477_alt#13535, ##active#13477_in_dense#13537, #D_prev#13476, #active#13477, #changed#13467, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_32cc982197434e959df70db927f689d6(v0,v1,v2,v3,v4,v5,v6)
        v6[] := true
        return v0,v6,v1,v2,v3,v4,v5
    end
end)

# block kernel 67
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13477_alt#13535, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = 1
    Finch.@finch_kernel function kernel_73b6c95b5cc54b4d8ee7d22da7735d1a(v0,v1,v2,v3,v4,v5,v6)
        v5 .= Inf
        for v13 = 1:v6
            v5[v13] <<Finch.initwrite(Inf)>>= v0[v13]
        end
        return v1,v5,v2,v3,v0,v4
    end
end)

# block kernel 68
# arguments: #D_stored#13541 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13477_size#13540 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_est#13542 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13477_use_dense#13539 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13477_alt#13535, ##active#13477_use_dense#13539, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a69b7253277a47c7a7191e27b06cf2e2(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := min(v0[],v1[])
        v9[] := (v8[] > (0.04 * v1[]))
        return v2,v9,v3,v4,v5,v6,v7
    end
end)

# block kernel 69
# arguments: #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_nnz_count#13538 :: FiberTensorFType(ElementLevelFType(fv=0)), ###active#13477_nnz_count#13538_local#16199 :: LocalScalarFType(_fill_value=StaticFill(np.int64(0)), _element_type=finch.int64)
# produces: ##active#13477_alt#13535, #D_prev#13468, #D_prev#13476, #active#13477, D, G, ##active#13477_nnz_count#13538
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_f3b34c4e3e0b4ddfaa301ca8653ec9e5(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= Inf
        v7 .= 0
        for v15 = 1:v8
            let v16 = v1[v15]
                let v17 = v0[v15]
                    v5[v15] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v17,v16),v16,Inf)
                    v7[] += !isequal(ifelse(!isequal(v17,v16),v16,Inf),Inf)
                end
            end
        end
        v6 .= 0
        v6[] := v7[]
        return v2,v3,v0,v5,v1,v4,v6
    end
end)

# block kernel 70
# arguments: ##active#13477_stored#13543 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13477_size#13544 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_use_dense#13539 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13477_to_sparse#13545 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13477_alt#13535, ##active#13477_to_sparse#13545, ##active#13477_use_dense#13539, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(0.0, Float64[]))
        v1 = Finch.Tensor(Finch.ElementLevel(0, Int64[]))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_a233185b32f54fc1abd80903fe952785(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := (v0[] > (0.04 * v1[]))
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= !(v8[])
        return v2,v9,v8,v3,v4,v5,v6,v7
    end
end)

# block kernel 71
# arguments: #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_use_dense#13539 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13477_alt#13535, ##active#13477_use_dense#13539, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_0e8968a176334543bcf7eda3a17104f1(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v0[v14]
                if !isequal(v15,Inf)
                    v6[v14] <<Finch.initwrite(Inf)>>= v15
                end
            end
        end
        return v6,v1,v2,v3,v0,v4,v5
    end
end)

# block kernel 72
# arguments: #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_use_dense#13539 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13477_alt#13535, ##active#13477_use_dense#13539, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = 1
    Finch.@finch_kernel function kernel_14879463c7c7418388c99f2de10aab99(v0,v1,v2,v3,v4,v5,v6,v7)
        v6 .= Inf
        for v14 = 1:v7
            let v15 = v1[v14]
                let v16 = v0[v14]
                    if !isequal(ifelse(!isequal(v16,v15),v15,Inf),Inf)
                        v6[v14] <<Finch.initwrite(Inf)>>= ifelse(!isequal(v16,v15),v15,Inf)
                    end
                end
            end
        end
        return v6,v2,v3,v0,v4,v1,v5
    end
end)

# block kernel 73
# arguments: ##active#13477_use_dense#13539 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13477_alt#13535, ##active#13477_in_dense#13537, ##active#13477_use_dense#13539, #D_prev#13468, #D_prev#13476, #active#13477, D, G
eval(let
        v0 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
    Finch.@finch_kernel function kernel_4cf04d36f38a40f3aebf20b7e0b61bb9(v0,v1,v2,v3,v4,v5,v6,v7)
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v0[]
        return v1,v7,v0,v2,v3,v4,v5,v6
    end
end)

# block kernel 74
# arguments: #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13477_alt#13535, ##active#13477_in_dense#13537, #D_prev#13468, #D_prev#13476, #active#13477, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_86e0961537dc41baa913ce389eb82a04(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        v7 .= Inf
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,Inf)
                    v2[v16] := v1[v16]
                end
                if !isequal(v17,Inf)
                    for v18 = 1:v12
                        v7[v18] <<min>>= (v17 + v3[v18,v16])
                    end
                end
            end
        end
        return v4,v5,v6,v2,v0,v1,v7,v3
    end
end)

# block kernel 75
# arguments: ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf)))
# produces: ##active#13477_alt#13535, ##active#13477_in_dense#13537, #D_prev#13468, #D_prev#13476, #active#13477, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_62157cc3d6e24ac7b066a70b2beffc89(v0,v1,v2,v3,v4,v5,v6,v7,v8,v12)
        v7 .= Inf
        for v16 = 1:v8
            let v17 = v0[v16]
                if !isequal(v17,Inf)
                    v2[v16] := v1[v16]
                end
                if !isequal(v17,Inf)
                    for v18 = 1:v12
                        v7[v18] <<min>>= (v17 + v3[v18,v16])
                    end
                end
            end
        end
        return v0,v4,v5,v2,v6,v1,v7,v3
    end
end)

# block kernel 76
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13468 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_alt#13535 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_prev#13476 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13477 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13467 :: FiberTensorFType(ElementLevelFType(fv=False)), ##changed#13467_local#16378 :: LocalScalarFType(_fill_value=StaticFill(np.False_), _element_type=finch.bool)
# produces: ##active#13477_alt#13535, ##active#13477_in_dense#13537, #D_prev#13476, #active#13477, #changed#13467, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.ElementLevel(false, Bool[]))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = 1
    Finch.@finch_kernel function kernel_f54b25e523cf4506bbd9b21ff501da36(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        v9 .= false
        for v19 = 1:v10
            v9[] |= !isequal(v0[v19],v2[v19])
        end
        v8 .= false
        v8[] := v9[]
        return v3,v4,v5,v6,v8,v0,v7
    end
end)

# block kernel 77
# arguments: ##active#13477_in_dense#13537 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13477_in_alt#13546 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13477_in_alt#13546, D
# reuses kernel_82c1b4172d7f4ffab4670038b6b0e2fe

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
    local nG0, D, _ok_13459, _condition_13460, __ok_13459_local_13562, _delta_13431, _start_13432, __start_13432_local_13577, _init_arg_13434, _D_bucket_13433, _ok_13441, _condition_13458, __delta_13431_local_13600, __ok_13441_local_13603, _bucket_13442, _remaining_13443, _condition_13448, _init_arg_13478, _active_13471, __active_13471_nnz_count_13491, _init_arg_13489, __active_13471_alt_13488, _lo_13444, _hi_13445, _changed_13461, _D_prev_13462, _D_reached_13446, __active_13471_in_dense_13490, __lo_13444_local_13728, __hi_13445_local_13731, __changed_13461_local_13734, __D_bucket_13433_prev_13470, __lo_13444_local_13807, __hi_13445_local_13810, __active_13471_size_13493, __D_bucket_13433_stored_13494, __active_13471_est_13495, __active_13471_use_dense_13492, ___active_13471_nnz_count_13491_local_13911, __active_13471_stored_13496, __active_13471_size_13497, __active_13471_to_sparse_13498, __changed_13461_local_14178, __active_13471_in_alt_13499, ___active_13471_nnz_count_13491_local_14203, __bucket_13442_local_13761, __start_13432_local_13764, __delta_13431_local_13767, __remaining_13443_local_13770, _G_L_13435, _G_H_13438, _bucket_13449, _remaining_13450, _condition_13457, __delta_13431_local_13658, _lo_13451, _hi_13452, _changed_13464, _D_prev_13465, __lo_13451_local_14261, __hi_13452_local_14264, _init_arg_13482, __D_bucket_13433_prev_13472, _active_13473, __active_13473_nnz_count_13503, _D_reached_13453, __changed_13464_local_14342, _init_arg_13501, __active_13473_alt_13500, __active_13473_in_dense_13502, __lo_13451_local_14420, __hi_13452_local_14423, __active_13473_size_13505, __D_bucket_13433_stored_13506, __active_13473_est_13507, __active_13473_use_dense_13504, ___active_13473_nnz_count_13503_local_14533, __active_13473_stored_13508, __active_13473_size_13509, __active_13473_to_sparse_13510, __changed_13464_local_14831, __active_13473_in_alt_13511, _init_arg_13484, __D_bucket_13433_prev_13474, _active_13475, __active_13475_nnz_count_13526, _D_reached_heavy_13455, __bucket_13449_local_14899, __start_13432_local_14902, __delta_13431_local_14905, __remaining_13450_local_14908, _init_arg_13524, __active_13475_alt_13523, __active_13475_in_dense_13525, _init_arg_13513, __active_13473_alt_13512, __active_13473_in_dense_13514, __lo_13451_local_15054, __hi_13452_local_15057, __changed_13464_local_15060, __lo_13451_local_15110, __hi_13452_local_15113, __active_13473_size_13516, __D_bucket_13433_stored_13517, __active_13473_est_13518, __active_13473_use_dense_13515, ___active_13473_nnz_count_13503_local_15256, __active_13473_stored_13519, __active_13473_size_13520, __active_13473_to_sparse_13521, __changed_13464_local_15617, __active_13473_in_alt_13522, ___active_13473_nnz_count_13503_local_15658, __active_13475_size_13528, __D_bucket_13433_stored_13529, __active_13475_est_13530, __active_13475_use_dense_13527, ___active_13475_nnz_count_13526_local_15742, __active_13475_stored_13531, __active_13475_size_13532, __active_13475_to_sparse_13533, __bucket_13449_local_16035, __start_13432_local_16038, __delta_13431_local_16041, __remaining_13450_local_16044, __active_13475_in_alt_13534, _init_arg_13469, _changed_13467, _D_prev_13468, _D_prev_13476, _active_13477, __active_13477_nnz_count_13538, D_new, __changed_13467_local_16100, _init_arg_13536, __active_13477_alt_13535, __active_13477_in_dense_13537, __active_13477_size_13540, _D_stored_13541, __active_13477_est_13542, __active_13477_use_dense_13539, ___active_13477_nnz_count_13538_local_16199, __active_13477_stored_13543, __active_13477_size_13544, __active_13477_to_sparse_13545, __changed_13467_local_16378, __active_13477_in_alt_13546
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13459 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13460 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    __ok_13459_local_13562 = Finch.Scalar{true, Bool}(true)
    (_condition_13460, D, G, ) = kernel_d11041cb1bec4715b0b2502e255715a7(D, source, G, _ok_13459, _condition_13460, __ok_13459_local_13562, finch_size(G, 0), finch_size(G, 1))
    __ok_13459_local_13562 = glam_release!(__ok_13459_local_13562, glam_args)
    _ok_13459 = glam_release!(_ok_13459, glam_args)
    if _condition_13460[]
        _condition_13460 = glam_release!(_condition_13460, glam_args)
        _delta_13431 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        __start_13432_local_13577 = Finch.Scalar{Inf, Float64}(Inf)
        (_delta_13431, _start_13432, D, G, ) = kernel_3518cd29e08146148a801b5a10e48e56(D, G, _delta_13431, _start_13432, __start_13432_local_13577, finch_size(D, 0))
        __start_13432_local_13577 = glam_release!(__start_13432_local_13577, glam_args)
        _init_arg_13434 = glam_size(D, 0)
        _D_bucket_13433 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13434[]))), Int(_init_arg_13434[])))
        _init_arg_13434 = glam_release!(_init_arg_13434, glam_args)
        _ok_13441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13458 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        __delta_13431_local_13600 = Finch.Scalar{0.0, Float64}(0.0)
        __ok_13441_local_13603 = Finch.Scalar{true, Bool}(true)
        (_D_bucket_13433, _condition_13458, _delta_13431, _start_13432, D, G, ) = kernel_54900bf80c7b4c2ea88426a269cd1984(G, _delta_13431, _D_bucket_13433, _start_13432, D, _ok_13441, _condition_13458, __delta_13431_local_13600, __ok_13441_local_13603, finch_size(G, 0), finch_size(G, 1))
        __delta_13431_local_13600 = glam_release!(__delta_13431_local_13600, glam_args)
        __ok_13441_local_13603 = glam_release!(__ok_13441_local_13603, glam_args)
        _ok_13441 = glam_release!(_ok_13441, glam_args)
        if _condition_13458[]
            _condition_13458 = glam_release!(_condition_13458, glam_args)
            _bucket_13442 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13443 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13448 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13433, _bucket_13442, _condition_13448, _delta_13431, _start_13432, D, G, ) = kernel_f674cac87f6646bfb012680edf6f7ba1(_D_bucket_13433, _delta_13431, _start_13432, D, G, _bucket_13442, _remaining_13443, _condition_13448)
            _remaining_13443 = glam_release!(_remaining_13443, glam_args)
            _init_arg_13478 = glam_size(_D_bucket_13433, 0)
            _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
            _active_13471 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13478[]))), Int(_init_arg_13478[])))
            _init_arg_13478 = glam_release!(_init_arg_13478, glam_args)
            __active_13471_nnz_count_13491 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13471_nnz_count_13491 = glam_release!(__active_13471_nnz_count_13491, glam_args)
            _init_arg_13489 = glam_size(_active_13471, 0)
            __active_13471_alt_13488 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13489[]))), Int(_init_arg_13489[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13489[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13489 = glam_release!(_init_arg_13489, glam_args)
            while _condition_13448[]
                _condition_13448 = glam_release!(_condition_13448, glam_args)
                _lo_13444 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13445 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13471_alt_13488, _active_13471, _bucket_13442, _changed_13461, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_b8c92cdd40b64c878d04c3d39db94476(_start_13432, _bucket_13442, _delta_13431, __active_13471_alt_13488, _active_13471, D, G, _lo_13444, _hi_13445, _changed_13461)
                while _changed_13461[]
                    _changed_13461 = glam_release!(_changed_13461, glam_args)
                    _D_prev_13462 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_reached_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                    _changed_13461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13471_in_dense_13490 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __lo_13444_local_13728 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13445_local_13731 = Finch.Scalar{0.0, Float64}(0.0)
                    __changed_13461_local_13734 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, _active_13471, _bucket_13442, _changed_13461, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_bc5f515fa60c434fb3ea288c386c348a(D, _lo_13444, _hi_13445, G, __active_13471_alt_13488, _active_13471, _bucket_13442, _delta_13431, _start_13432, _D_prev_13462, _D_bucket_13433, _D_reached_13446, _changed_13461, __active_13471_in_dense_13490, __lo_13444_local_13728, __hi_13445_local_13731, __changed_13461_local_13734, finch_size(D, 0))
                    __changed_13461_local_13734 = glam_release!(__changed_13461_local_13734, glam_args)
                    __hi_13445_local_13731 = glam_release!(__hi_13445_local_13731, glam_args)
                    __lo_13444_local_13728 = glam_release!(__lo_13444_local_13728, glam_args)
                    _D_prev_13462 = glam_release!(_D_prev_13462, glam_args)
                    _D_reached_13446 = glam_release!(_D_reached_13446, glam_args)
                    while _changed_13461[]
                        _changed_13461 = glam_release!(_changed_13461, glam_args)
                        _D_prev_13462 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13444_local_13807 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13445_local_13810 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13433_prev_13470, __active_13471_alt_13488, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_17cc800555d145dda9d9463c4ee8d127(D, _lo_13444, _hi_13445, __D_bucket_13433_prev_13470, __active_13471_alt_13488, _active_13471, _bucket_13442, _delta_13431, _start_13432, G, _D_prev_13462, _D_bucket_13433, __lo_13444_local_13807, __hi_13445_local_13810, finch_size(D, 0))
                        __active_13471_in_dense_13490 = glam_release!(__active_13471_in_dense_13490, glam_args)
                        __hi_13445_local_13810 = glam_release!(__hi_13445_local_13810, glam_args)
                        __lo_13444_local_13807 = glam_release!(__lo_13444_local_13807, glam_args)
                        __active_13471_size_13493 = glam_size(_active_13471, 0)
                        __D_bucket_13433_stored_13494 = glam_dimension_size(_D_bucket_13433, 0)
                        __active_13471_est_13495 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13471_use_dense_13492 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_77cd0c471e1c455fab25221079502e53(__D_bucket_13433_stored_13494, __active_13471_size_13493, __D_bucket_13433_prev_13470, __active_13471_alt_13488, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_est_13495, __active_13471_use_dense_13492)
                        __D_bucket_13433_stored_13494 = glam_release!(__D_bucket_13433_stored_13494, glam_args)
                        __active_13471_est_13495 = glam_release!(__active_13471_est_13495, glam_args)
                        __active_13471_size_13493 = glam_release!(__active_13471_size_13493, glam_args)
                        if __active_13471_use_dense_13492[]
                            _active_13471 = glam_release!(_active_13471, glam_args)
                            _active_13471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_13433_prev_13470, 0), ))
                            __active_13471_nnz_count_13491 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13471_nnz_count_13491_local_13911 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13433_prev_13470, __active_13471_alt_13488, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_nnz_count_13491, ) = kernel_f9499260ac0a4dbaaab1268b02027bd8(__D_bucket_13433_prev_13470, _D_bucket_13433, __active_13471_alt_13488, _D_prev_13462, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, _active_13471, __active_13471_nnz_count_13491, ___active_13471_nnz_count_13491_local_13911, finch_size(__D_bucket_13433_prev_13470, 0))
                            ___active_13471_nnz_count_13491_local_13911 = glam_release!(___active_13471_nnz_count_13491_local_13911, glam_args)
                            __active_13471_use_dense_13492 = glam_release!(__active_13471_use_dense_13492, glam_args)
                            __active_13471_stored_13496 = glam_nnz(_active_13471, __active_13471_nnz_count_13491, 0)
                            __active_13471_nnz_count_13491 = glam_release!(__active_13471_nnz_count_13491, glam_args)
                            __active_13471_size_13497 = glam_size(_active_13471, 0)
                            __active_13471_use_dense_13492 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13471_to_sparse_13498 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_to_sparse_13498, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_bfb67ffdc7574dc4b4c4867f77c6c5d0(__active_13471_stored_13496, __active_13471_size_13497, __D_bucket_13433_prev_13470, __active_13471_alt_13488, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_use_dense_13492, __active_13471_to_sparse_13498)
                            __active_13471_size_13497 = glam_release!(__active_13471_size_13497, glam_args)
                            __active_13471_stored_13496 = glam_release!(__active_13471_stored_13496, glam_args)
                            if __active_13471_to_sparse_13498[]
                                __active_13471_to_sparse_13498 = glam_release!(__active_13471_to_sparse_13498, glam_args)
                                __active_13471_alt_13488 = glam_release!(__active_13471_alt_13488, glam_args)
                                __active_13471_alt_13488 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13471, 0), ))
                                (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_03849748f9d044ad8be12f2b72ab10f3(_active_13471, __D_bucket_13433_prev_13470, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_alt_13488, finch_size(_active_13471, 0))
                            else
                                __active_13471_to_sparse_13498 = glam_release!(__active_13471_to_sparse_13498, glam_args)
                            end
                        else
                            __active_13471_alt_13488 = glam_release!(__active_13471_alt_13488, glam_args)
                            __active_13471_alt_13488 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13433_prev_13470, 0), ))
                            (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_ea4e44170bf54d26b69253f42357166a(__D_bucket_13433_prev_13470, _D_bucket_13433, __active_13471_use_dense_13492, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_alt_13488, finch_size(__D_bucket_13433_prev_13470, 0))
                        end
                        __active_13471_in_dense_13490 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, __active_13471_use_dense_13492, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_31b021643cd343618b202fce3f3d292e(__active_13471_use_dense_13492, __D_bucket_13433_prev_13470, __active_13471_alt_13488, _D_bucket_13433, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, __active_13471_in_dense_13490)
                        if __active_13471_use_dense_13492[]
                            __active_13471_use_dense_13492 = glam_release!(__active_13471_use_dense_13492, glam_args)
                            _D_reached_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, _D_prev_13462, _D_reached_13446, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_9e11d983519c4a559a33f987bee6e7cb(_active_13471, _D_bucket_13433, __D_bucket_13433_prev_13470, G, __active_13471_alt_13488, __active_13471_in_dense_13490, _D_prev_13462, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, _D_reached_13446, finch_size(_active_13471, 0), finch_size(G, 1))
                            _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                        else
                            __active_13471_use_dense_13492 = glam_release!(__active_13471_use_dense_13492, glam_args)
                            _D_reached_13446 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, _D_prev_13462, _D_reached_13446, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_3297adad71c743168fe48777f270fba3(__active_13471_alt_13488, _D_bucket_13433, __D_bucket_13433_prev_13470, G, __active_13471_in_dense_13490, _D_prev_13462, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, _D_reached_13446, finch_size(__active_13471_alt_13488, 0), finch_size(G, 1))
                            _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                        end
                        _changed_13461 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13461_local_14178 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, _active_13471, _bucket_13442, _changed_13461, _delta_13431, _hi_13445, _lo_13444, _start_13432, D, G, ) = kernel_532e286c29d44183a458a6f1e6063cf9(D, _D_reached_13446, _D_prev_13462, __D_bucket_13433_prev_13470, __active_13471_alt_13488, __active_13471_in_dense_13490, _active_13471, _bucket_13442, _delta_13431, _hi_13445, _lo_13444, _start_13432, G, _changed_13461, __changed_13461_local_14178, finch_size(D, 0))
                        __changed_13461_local_14178 = glam_release!(__changed_13461_local_14178, glam_args)
                        _D_prev_13462 = glam_release!(_D_prev_13462, glam_args)
                        _D_reached_13446 = glam_release!(_D_reached_13446, glam_args)
                    end
                    _changed_13461 = glam_release!(_changed_13461, glam_args)
                    __active_13471_in_alt_13499 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13471_alt_13488, __active_13471_in_alt_13499, _active_13471, _bucket_13442, _delta_13431, _start_13432, D, G, ) = kernel_e346f8fe9d4a47ce9f9c525aafa47972(__active_13471_in_dense_13490, __active_13471_alt_13488, _active_13471, _bucket_13442, _delta_13431, _start_13432, D, G, __active_13471_in_alt_13499)
                    __D_bucket_13433_prev_13470 = glam_release!(__D_bucket_13433_prev_13470, glam_args)
                    __active_13471_in_dense_13490 = glam_release!(__active_13471_in_dense_13490, glam_args)
                    _hi_13445 = glam_release!(_hi_13445, glam_args)
                    _lo_13444 = glam_release!(_lo_13444, glam_args)
                    if __active_13471_in_alt_13499[]
                        __active_13471_in_alt_13499 = glam_release!(__active_13471_in_alt_13499, glam_args)
                        _active_13471 = glam_release!(_active_13471, glam_args)
                        _active_13471 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13471_alt_13488, 0), ))
                        __active_13471_nnz_count_13491 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13471_nnz_count_13491_local_14203 = Finch.Scalar{0, Int64}(0)
                        (__active_13471_alt_13488, _active_13471, _bucket_13442, _delta_13431, _start_13432, D, G, __active_13471_nnz_count_13491, ) = kernel_27d8bb4c9a334717b41295e41545b767(__active_13471_alt_13488, _bucket_13442, _delta_13431, _start_13432, D, G, _active_13471, __active_13471_nnz_count_13491, ___active_13471_nnz_count_13491_local_14203, finch_size(__active_13471_alt_13488, 0))
                        ___active_13471_nnz_count_13491_local_14203 = glam_release!(___active_13471_nnz_count_13491_local_14203, glam_args)
                        __active_13471_nnz_count_13491 = glam_release!(__active_13471_nnz_count_13491, glam_args)
                    else
                        __active_13471_in_alt_13499 = glam_release!(__active_13471_in_alt_13499, glam_args)
                    end
                    break
                end
                _changed_13461 = glam_release!(_changed_13461, glam_args)
                _remaining_13443 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13448 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13442_local_13761 = Finch.Scalar{0, Int64}(0)
                __start_13432_local_13764 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13431_local_13767 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13443_local_13770 = Finch.Scalar{0, Int64}(0)
                (__active_13471_alt_13488, _active_13471, _bucket_13442, _condition_13448, _delta_13431, _start_13432, D, G, ) = kernel_998918c802504e2fac7e0f1f7ed13403(_bucket_13442, D, _start_13432, _delta_13431, __active_13471_alt_13488, _active_13471, G, _remaining_13443, _condition_13448, __bucket_13442_local_13761, __start_13432_local_13764, __delta_13431_local_13767, __remaining_13443_local_13770, finch_size(D, 0))
                __bucket_13442_local_13761 = glam_release!(__bucket_13442_local_13761, glam_args)
                __delta_13431_local_13767 = glam_release!(__delta_13431_local_13767, glam_args)
                __remaining_13443_local_13770 = glam_release!(__remaining_13443_local_13770, glam_args)
                __start_13432_local_13764 = glam_release!(__start_13432_local_13764, glam_args)
                _hi_13445 = glam_release!(_hi_13445, glam_args)
                _lo_13444 = glam_release!(_lo_13444, glam_args)
                _remaining_13443 = glam_release!(_remaining_13443, glam_args)
            end
            _condition_13448 = glam_release!(_condition_13448, glam_args)
            __active_13471_alt_13488 = glam_release!(__active_13471_alt_13488, glam_args)
            _active_13471 = glam_release!(_active_13471, glam_args)
            _bucket_13442 = glam_release!(_bucket_13442, glam_args)
            _delta_13431 = glam_release!(_delta_13431, glam_args)
            _start_13432 = glam_release!(_start_13432, glam_args)
        else
            _condition_13458 = glam_release!(_condition_13458, glam_args)
            _G_L_13435 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13438 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _bucket_13449 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __delta_13431_local_13658 = Finch.Scalar{0.0, Float64}(0.0)
            (_D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _condition_13457, _delta_13431, _start_13432, D, ) = kernel_8d5c00f59f1f4ce0a756edf1e5f792eb(_delta_13431, G, _D_bucket_13433, _start_13432, D, _G_L_13435, _G_H_13438, _bucket_13449, _remaining_13450, _condition_13457, __delta_13431_local_13658, finch_size(G, 0), finch_size(G, 1))
            __delta_13431_local_13658 = glam_release!(__delta_13431_local_13658, glam_args)
            _remaining_13450 = glam_release!(_remaining_13450, glam_args)
            while _condition_13457[]
                _condition_13457 = glam_release!(_condition_13457, glam_args)
                _lo_13451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13452 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (_D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_6ab7aabfc11448089b23826fda224295(_start_13432, _bucket_13449, _delta_13431, _D_bucket_13433, _G_H_13438, _G_L_13435, D, _lo_13451, _hi_13452, _changed_13464)
                while _changed_13464[]
                    _changed_13464 = glam_release!(_changed_13464, glam_args)
                    _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                    _D_prev_13465 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                    __lo_13451_local_14261 = Finch.Scalar{0.0, Float64}(0.0)
                    __hi_13452_local_14264 = Finch.Scalar{0.0, Float64}(0.0)
                    (_D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_69ff88fb1cc34593b99cccaa82f29c81(D, _lo_13451, _hi_13452, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _start_13432, _D_prev_13465, _D_bucket_13433, __lo_13451_local_14261, __hi_13452_local_14264, finch_size(D, 0))
                    __hi_13452_local_14264 = glam_release!(__hi_13452_local_14264, glam_args)
                    __lo_13451_local_14261 = glam_release!(__lo_13451_local_14261, glam_args)
                    _init_arg_13482 = glam_size(_D_bucket_13433, 0)
                    __D_bucket_13433_prev_13472 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13433, 0), ))
                    (__D_bucket_13433_prev_13472, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _hi_13452, _init_arg_13482, _lo_13451, _start_13432, D, ) = kernel_141e59dfa1884c1ca7e09d6aff2753f9(_D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _hi_13452, _init_arg_13482, _lo_13451, _start_13432, D, __D_bucket_13433_prev_13472, finch_size(_D_bucket_13433, 0))
                    _active_13473 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13482[]))), Int(_init_arg_13482[])))
                    _init_arg_13482 = glam_release!(_init_arg_13482, glam_args)
                    __active_13473_nnz_count_13503 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                    __active_13473_nnz_count_13503 = glam_release!(__active_13473_nnz_count_13503, glam_args)
                    _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13435, 1), ))
                    _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __changed_13464_local_14342 = Finch.Scalar{false, Bool}(false)
                    (__D_bucket_13433_prev_13472, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_83dba05c52f043038e302768f3fde8db(_D_bucket_13433, _G_L_13435, D, _D_prev_13465, __D_bucket_13433_prev_13472, _G_H_13438, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, _D_reached_13453, _changed_13464, __changed_13464_local_14342, finch_size(_D_bucket_13433, 0), finch_size(_G_L_13435, 1))
                    __changed_13464_local_14342 = glam_release!(__changed_13464_local_14342, glam_args)
                    _D_prev_13465 = glam_release!(_D_prev_13465, glam_args)
                    _D_reached_13453 = glam_release!(_D_reached_13453, glam_args)
                    _init_arg_13501 = glam_size(_active_13473, 0)
                    __active_13473_alt_13500 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13501[]))), Int(_init_arg_13501[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13501[])), Finch.PlusOneVector(Int64[])))
                    _init_arg_13501 = glam_release!(_init_arg_13501, glam_args)
                    __active_13473_in_dense_13502 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_1ef06a97102d440cb47797e35bf791ba(__D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_in_dense_13502)
                    while _changed_13464[]
                        _changed_13464 = glam_release!(_changed_13464, glam_args)
                        _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                        _D_prev_13465 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __lo_13451_local_14420 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13452_local_14423 = Finch.Scalar{0.0, Float64}(0.0)
                        (__D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_40e7bf77f44e456fa351ae29f16fba09(D, _lo_13451, _hi_13452, __D_bucket_13433_prev_13472, __active_13473_alt_13500, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _start_13432, _D_prev_13465, _D_bucket_13433, __lo_13451_local_14420, __hi_13452_local_14423, finch_size(D, 0))
                        __active_13473_in_dense_13502 = glam_release!(__active_13473_in_dense_13502, glam_args)
                        __hi_13452_local_14423 = glam_release!(__hi_13452_local_14423, glam_args)
                        __lo_13451_local_14420 = glam_release!(__lo_13451_local_14420, glam_args)
                        __active_13473_size_13505 = glam_size(_active_13473, 0)
                        __D_bucket_13433_stored_13506 = glam_dimension_size(_D_bucket_13433, 0)
                        __active_13473_est_13507 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13473_use_dense_13504 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_e3eacebe3ec54d9d839ea2fdf11ce20e(__D_bucket_13433_stored_13506, __active_13473_size_13505, __D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_est_13507, __active_13473_use_dense_13504)
                        __D_bucket_13433_stored_13506 = glam_release!(__D_bucket_13433_stored_13506, glam_args)
                        __active_13473_est_13507 = glam_release!(__active_13473_est_13507, glam_args)
                        __active_13473_size_13505 = glam_release!(__active_13473_size_13505, glam_args)
                        if __active_13473_use_dense_13504[]
                            _active_13473 = glam_release!(_active_13473, glam_args)
                            _active_13473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_13433_prev_13472, 0), ))
                            __active_13473_nnz_count_13503 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13473_nnz_count_13503_local_14533 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_nnz_count_13503, ) = kernel_a437a2a91edd4173bea82e538f574e65(__D_bucket_13433_prev_13472, _D_bucket_13433, __active_13473_alt_13500, _D_prev_13465, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _active_13473, __active_13473_nnz_count_13503, ___active_13473_nnz_count_13503_local_14533, finch_size(__D_bucket_13433_prev_13472, 0))
                            ___active_13473_nnz_count_13503_local_14533 = glam_release!(___active_13473_nnz_count_13503_local_14533, glam_args)
                            __active_13473_use_dense_13504 = glam_release!(__active_13473_use_dense_13504, glam_args)
                            __active_13473_stored_13508 = glam_nnz(_active_13473, __active_13473_nnz_count_13503, 0)
                            __active_13473_nnz_count_13503 = glam_release!(__active_13473_nnz_count_13503, glam_args)
                            __active_13473_size_13509 = glam_size(_active_13473, 0)
                            __active_13473_use_dense_13504 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13473_to_sparse_13510 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_to_sparse_13510, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_628c484b2b654357a7c5ed887560e7e0(__active_13473_stored_13508, __active_13473_size_13509, __D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_use_dense_13504, __active_13473_to_sparse_13510)
                            __active_13473_size_13509 = glam_release!(__active_13473_size_13509, glam_args)
                            __active_13473_stored_13508 = glam_release!(__active_13473_stored_13508, glam_args)
                            if __active_13473_to_sparse_13510[]
                                __active_13473_to_sparse_13510 = glam_release!(__active_13473_to_sparse_13510, glam_args)
                                __active_13473_alt_13500 = glam_release!(__active_13473_alt_13500, glam_args)
                                __active_13473_alt_13500 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13473, 0), ))
                                (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_ac6839ff9d634842a1ff7b0451453521(_active_13473, __D_bucket_13433_prev_13472, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_alt_13500, finch_size(_active_13473, 0))
                            else
                                __active_13473_to_sparse_13510 = glam_release!(__active_13473_to_sparse_13510, glam_args)
                            end
                        else
                            __active_13473_alt_13500 = glam_release!(__active_13473_alt_13500, glam_args)
                            __active_13473_alt_13500 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13433_prev_13472, 0), ))
                            (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_23a8082838c144c3be1e6691c16de1a4(__D_bucket_13433_prev_13472, _D_bucket_13433, __active_13473_use_dense_13504, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_alt_13500, finch_size(__D_bucket_13433_prev_13472, 0))
                        end
                        __active_13473_in_dense_13502 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, __active_13473_use_dense_13504, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_3bacbb871472495fac734949a5dbfe22(__active_13473_use_dense_13504, __D_bucket_13433_prev_13472, __active_13473_alt_13500, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_in_dense_13502)
                        if __active_13473_use_dense_13504[]
                            __active_13473_use_dense_13504 = glam_release!(__active_13473_use_dense_13504, glam_args)
                            _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13435, 1), ))
                            (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_bucket_13433, _D_prev_13465, _D_reached_13453, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_781a804be65241d3b7588f9c65a5bdc3(_active_13473, _D_bucket_13433, __D_bucket_13433_prev_13472, _G_L_13435, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_prev_13465, _G_H_13438, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _D_reached_13453, finch_size(_active_13473, 0), finch_size(_G_L_13435, 1))
                        else
                            __active_13473_use_dense_13504 = glam_release!(__active_13473_use_dense_13504, glam_args)
                            _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13435, 1), ))
                            (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_bucket_13433, _D_prev_13465, _D_reached_13453, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_36dac95160e445f087dfbace9919f079(__active_13473_alt_13500, _D_bucket_13433, __D_bucket_13433_prev_13472, _G_L_13435, __active_13473_in_dense_13502, _D_prev_13465, _G_H_13438, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _D_reached_13453, finch_size(__active_13473_alt_13500, 0), finch_size(_G_L_13435, 1))
                        end
                        _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __changed_13464_local_14831 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_8900f10df13a49afaffd1bbac3d435ca(D, _D_reached_13453, _D_prev_13465, __D_bucket_13433_prev_13472, __active_13473_alt_13500, __active_13473_in_dense_13502, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, _changed_13464, __changed_13464_local_14831, finch_size(D, 0))
                        __changed_13464_local_14831 = glam_release!(__changed_13464_local_14831, glam_args)
                        _D_prev_13465 = glam_release!(_D_prev_13465, glam_args)
                        _D_reached_13453 = glam_release!(_D_reached_13453, glam_args)
                    end
                    _changed_13464 = glam_release!(_changed_13464, glam_args)
                    __active_13473_in_alt_13511 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13473_in_alt_13511, _D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_a89d3d6e4cce4bd1955cbfeaaf7e9f1f(__active_13473_in_dense_13502, _D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _start_13432, D, __active_13473_in_alt_13511)
                    __D_bucket_13433_prev_13472 = glam_release!(__D_bucket_13433_prev_13472, glam_args)
                    __active_13473_alt_13500 = glam_release!(__active_13473_alt_13500, glam_args)
                    __active_13473_in_dense_13502 = glam_release!(__active_13473_in_dense_13502, glam_args)
                    _active_13473 = glam_release!(_active_13473, glam_args)
                    _hi_13452 = glam_release!(_hi_13452, glam_args)
                    _lo_13451 = glam_release!(_lo_13451, glam_args)
                    if __active_13473_in_alt_13511[]
                        __active_13473_in_alt_13511 = glam_release!(__active_13473_in_alt_13511, glam_args)
                    else
                        __active_13473_in_alt_13511 = glam_release!(__active_13473_in_alt_13511, glam_args)
                    end
                    break
                end
                _changed_13464 = glam_release!(_changed_13464, glam_args)
                _init_arg_13484 = glam_size(_D_bucket_13433, 0)
                _hi_13452 = glam_release!(_hi_13452, glam_args)
                _lo_13451 = glam_release!(_lo_13451, glam_args)
                __D_bucket_13433_prev_13474 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_bucket_13433, 0), ))
                (__D_bucket_13433_prev_13474, _D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _init_arg_13484, _start_13432, D, ) = kernel_66616617f173471c932c392c401f3074(_D_bucket_13433, _G_H_13438, _G_L_13435, _bucket_13449, _delta_13431, _init_arg_13484, _start_13432, D, __D_bucket_13433_prev_13474, finch_size(_D_bucket_13433, 0))
                _active_13475 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13484[]))), Int(_init_arg_13484[])))
                __active_13475_nnz_count_13526 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13475_nnz_count_13526 = glam_release!(__active_13475_nnz_count_13526, glam_args)
                _D_reached_heavy_13455 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13438, 1), ))
                _remaining_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __bucket_13449_local_14899 = Finch.Scalar{0, Int64}(0)
                __start_13432_local_14902 = Finch.Scalar{Inf, Float64}(Inf)
                __delta_13431_local_14905 = Finch.Scalar{0.0, Float64}(0.0)
                __remaining_13450_local_14908 = Finch.Scalar{0, Int64}(0)
                (__D_bucket_13433_prev_13474, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13475, _bucket_13449, _condition_13457, _delta_13431, _init_arg_13484, _start_13432, D, ) = kernel_4b2a8d471f6644b99f6f3239841b2382(_D_bucket_13433, _G_H_13438, D, _bucket_13449, _start_13432, _delta_13431, __D_bucket_13433_prev_13474, _G_L_13435, _active_13475, _init_arg_13484, _D_reached_heavy_13455, _remaining_13450, _condition_13457, __bucket_13449_local_14899, __start_13432_local_14902, __delta_13431_local_14905, __remaining_13450_local_14908, finch_size(_D_bucket_13433, 0), finch_size(_G_H_13438, 1))
                __bucket_13449_local_14899 = glam_release!(__bucket_13449_local_14899, glam_args)
                __delta_13431_local_14905 = glam_release!(__delta_13431_local_14905, glam_args)
                __remaining_13450_local_14908 = glam_release!(__remaining_13450_local_14908, glam_args)
                __start_13432_local_14902 = glam_release!(__start_13432_local_14902, glam_args)
                _D_reached_heavy_13455 = glam_release!(_D_reached_heavy_13455, glam_args)
                _remaining_13450 = glam_release!(_remaining_13450, glam_args)
                _active_13473 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13484[]))), Int(_init_arg_13484[])))
                _init_arg_13484 = glam_release!(_init_arg_13484, glam_args)
                __active_13473_nnz_count_13503 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
                __active_13473_nnz_count_13503 = glam_release!(__active_13473_nnz_count_13503, glam_args)
                _init_arg_13524 = glam_size(_active_13475, 0)
                __active_13475_alt_13523 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13524[]))), Int(_init_arg_13524[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13524[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13524 = glam_release!(_init_arg_13524, glam_args)
                __active_13475_in_dense_13525 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_bucket_13433_prev_13474, __active_13475_alt_13523, __active_13475_in_dense_13525, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _condition_13457, _delta_13431, _start_13432, D, ) = kernel_471b7b35f3554059b85c46b747f08818(__D_bucket_13433_prev_13474, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _condition_13457, _delta_13431, _start_13432, D, __active_13475_in_dense_13525)
                _init_arg_13513 = glam_size(_active_13473, 0)
                __active_13473_alt_13512 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13513[]))), Int(_init_arg_13513[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13513[])), Finch.PlusOneVector(Int64[])))
                _init_arg_13513 = glam_release!(_init_arg_13513, glam_args)
                while _condition_13457[]
                    _condition_13457 = glam_release!(_condition_13457, glam_args)
                    _lo_13451 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _hi_13452 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_4cebb62575eb4f3eb8f8861eb5f0be2b(_start_13432, _bucket_13449, _delta_13431, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, D, _lo_13451, _hi_13452, _changed_13464)
                    __active_13475_in_dense_13525 = glam_release!(__active_13475_in_dense_13525, glam_args)
                    while _changed_13464[]
                        _changed_13464 = glam_release!(_changed_13464, glam_args)
                        _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                        _D_prev_13465 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        __D_bucket_13433_prev_13472 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                        _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                        _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13473_in_dense_13514 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __lo_13451_local_15054 = Finch.Scalar{0.0, Float64}(0.0)
                        __hi_13452_local_15057 = Finch.Scalar{0.0, Float64}(0.0)
                        __changed_13464_local_15060 = Finch.Scalar{false, Bool}(false)
                        (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_5bd49d7c6f25443aa90237417f110c5a(D, _lo_13451, _hi_13452, _G_L_13435, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _G_H_13438, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, _D_prev_13465, _D_bucket_13433, __D_bucket_13433_prev_13472, _D_reached_13453, _changed_13464, __active_13473_in_dense_13514, __lo_13451_local_15054, __hi_13452_local_15057, __changed_13464_local_15060, finch_size(D, 0))
                        __changed_13464_local_15060 = glam_release!(__changed_13464_local_15060, glam_args)
                        __hi_13452_local_15057 = glam_release!(__hi_13452_local_15057, glam_args)
                        __lo_13451_local_15054 = glam_release!(__lo_13451_local_15054, glam_args)
                        _D_prev_13465 = glam_release!(_D_prev_13465, glam_args)
                        _D_reached_13453 = glam_release!(_D_reached_13453, glam_args)
                        while _changed_13464[]
                            _changed_13464 = glam_release!(_changed_13464, glam_args)
                            _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                            _D_prev_13465 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            _D_bucket_13433 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                            __lo_13451_local_15110 = Finch.Scalar{0.0, Float64}(0.0)
                            __hi_13452_local_15113 = Finch.Scalar{0.0, Float64}(0.0)
                            (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_af67e328aee04c05bbd211a98adb9f8a(D, _lo_13451, _hi_13452, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, _D_prev_13465, _D_bucket_13433, __lo_13451_local_15110, __hi_13452_local_15113, finch_size(D, 0))
                            __active_13473_in_dense_13514 = glam_release!(__active_13473_in_dense_13514, glam_args)
                            __hi_13452_local_15113 = glam_release!(__hi_13452_local_15113, glam_args)
                            __lo_13451_local_15110 = glam_release!(__lo_13451_local_15110, glam_args)
                            __active_13473_size_13516 = glam_size(_active_13473, 0)
                            __D_bucket_13433_stored_13517 = glam_dimension_size(_D_bucket_13433, 0)
                            __active_13473_est_13518 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                            __active_13473_use_dense_13515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_bfb46293addf4c60bb9577bfbaaa5b7c(__D_bucket_13433_stored_13517, __active_13473_size_13516, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_est_13518, __active_13473_use_dense_13515)
                            __D_bucket_13433_stored_13517 = glam_release!(__D_bucket_13433_stored_13517, glam_args)
                            __active_13473_est_13518 = glam_release!(__active_13473_est_13518, glam_args)
                            __active_13473_size_13516 = glam_release!(__active_13473_size_13516, glam_args)
                            if __active_13473_use_dense_13515[]
                                _active_13473 = glam_release!(_active_13473, glam_args)
                                _active_13473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_13433_prev_13472, 0), ))
                                __active_13473_nnz_count_13503 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                                ___active_13473_nnz_count_13503_local_15256 = Finch.Scalar{0, Int64}(0)
                                (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_nnz_count_13503, ) = kernel_0e32049ccc864470896809c366293b05(__D_bucket_13433_prev_13472, _D_bucket_13433, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _active_13473, __active_13473_nnz_count_13503, ___active_13473_nnz_count_13503_local_15256, finch_size(__D_bucket_13433_prev_13472, 0))
                                ___active_13473_nnz_count_13503_local_15256 = glam_release!(___active_13473_nnz_count_13503_local_15256, glam_args)
                                __active_13473_use_dense_13515 = glam_release!(__active_13473_use_dense_13515, glam_args)
                                __active_13473_stored_13519 = glam_nnz(_active_13473, __active_13473_nnz_count_13503, 0)
                                __active_13473_nnz_count_13503 = glam_release!(__active_13473_nnz_count_13503, glam_args)
                                __active_13473_size_13520 = glam_size(_active_13473, 0)
                                __active_13473_use_dense_13515 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                __active_13473_to_sparse_13521 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                                (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_to_sparse_13521, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_92b36ddae0854541bb74a80697785abe(__active_13473_stored_13519, __active_13473_size_13520, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_use_dense_13515, __active_13473_to_sparse_13521)
                                __active_13473_size_13520 = glam_release!(__active_13473_size_13520, glam_args)
                                __active_13473_stored_13519 = glam_release!(__active_13473_stored_13519, glam_args)
                                if __active_13473_to_sparse_13521[]
                                    __active_13473_to_sparse_13521 = glam_release!(__active_13473_to_sparse_13521, glam_args)
                                    __active_13473_alt_13512 = glam_release!(__active_13473_alt_13512, glam_args)
                                    __active_13473_alt_13512 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13473, 0), ))
                                    (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_c9faf4d77f464cd69ee1cc940ee25d39(_active_13473, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_alt_13512, finch_size(_active_13473, 0))
                                else
                                    __active_13473_to_sparse_13521 = glam_release!(__active_13473_to_sparse_13521, glam_args)
                                end
                            else
                                __active_13473_alt_13512 = glam_release!(__active_13473_alt_13512, glam_args)
                                __active_13473_alt_13512 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13433_prev_13472, 0), ))
                                (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_d39df16b02f24b55b0b255d91353905d(__D_bucket_13433_prev_13472, _D_bucket_13433, __D_bucket_13433_prev_13474, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_alt_13512, finch_size(__D_bucket_13433_prev_13472, 0))
                            end
                            __active_13473_in_dense_13514 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13473_use_dense_13515, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_f1464fe947f14499be62c155a4f31651(__active_13473_use_dense_13515, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, __active_13473_in_dense_13514)
                            if __active_13473_use_dense_13515[]
                                __active_13473_use_dense_13515 = glam_release!(__active_13473_use_dense_13515, glam_args)
                                _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13435, 1), ))
                                (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _D_reached_13453, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_a9606a63827b40999f474bbc955bce5c(_active_13473, _D_bucket_13433, __D_bucket_13433_prev_13472, _G_L_13435, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_prev_13465, _G_H_13438, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _D_reached_13453, finch_size(_active_13473, 0), finch_size(_G_L_13435, 1))
                            else
                                __active_13473_use_dense_13515 = glam_release!(__active_13473_use_dense_13515, glam_args)
                                _D_reached_13453 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13435, 1), ))
                                (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_bucket_13433, _D_prev_13465, _D_reached_13453, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_39082136b6504970813a7b56f97af8f9(__active_13473_alt_13512, _D_bucket_13433, __D_bucket_13433_prev_13472, _G_L_13435, __D_bucket_13433_prev_13474, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_prev_13465, _G_H_13438, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, _D_reached_13453, finch_size(__active_13473_alt_13512, 0), finch_size(_G_L_13435, 1))
                            end
                            _changed_13464 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __changed_13464_local_15617 = Finch.Scalar{false, Bool}(false)
                            (__D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _changed_13464, _delta_13431, _hi_13452, _lo_13451, _start_13432, D, ) = kernel_0881fab211b447bd9f049d4b96a03ec6(D, _D_reached_13453, _D_prev_13465, __D_bucket_13433_prev_13472, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_dense_13514, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _hi_13452, _lo_13451, _start_13432, _changed_13464, __changed_13464_local_15617, finch_size(D, 0))
                            __changed_13464_local_15617 = glam_release!(__changed_13464_local_15617, glam_args)
                            _D_prev_13465 = glam_release!(_D_prev_13465, glam_args)
                            _D_reached_13453 = glam_release!(_D_reached_13453, glam_args)
                        end
                        _changed_13464 = glam_release!(_changed_13464, glam_args)
                        __active_13473_in_alt_13522 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13473_in_alt_13522, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_73bcfd0ebe5740618a997373aa39a3ae(__active_13473_in_dense_13514, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13473_in_alt_13522)
                        __D_bucket_13433_prev_13472 = glam_release!(__D_bucket_13433_prev_13472, glam_args)
                        __active_13473_in_dense_13514 = glam_release!(__active_13473_in_dense_13514, glam_args)
                        _hi_13452 = glam_release!(_hi_13452, glam_args)
                        _lo_13451 = glam_release!(_lo_13451, glam_args)
                        if __active_13473_in_alt_13522[]
                            __active_13473_in_alt_13522 = glam_release!(__active_13473_in_alt_13522, glam_args)
                            _active_13473 = glam_release!(_active_13473, glam_args)
                            _active_13473 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__active_13473_alt_13512, 0), ))
                            __active_13473_nnz_count_13503 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            ___active_13473_nnz_count_13503_local_15658 = Finch.Scalar{0, Int64}(0)
                            (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13473_nnz_count_13503, ) = kernel_e0d5fc1071ad418f90893ffc66ed3692(__active_13473_alt_13512, __D_bucket_13433_prev_13474, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, _active_13473, __active_13473_nnz_count_13503, ___active_13473_nnz_count_13503_local_15658, finch_size(__active_13473_alt_13512, 0))
                            ___active_13473_nnz_count_13503_local_15658 = glam_release!(___active_13473_nnz_count_13503_local_15658, glam_args)
                            __active_13473_nnz_count_13503 = glam_release!(__active_13473_nnz_count_13503, glam_args)
                        else
                            __active_13473_in_alt_13522 = glam_release!(__active_13473_in_alt_13522, glam_args)
                        end
                        break
                    end
                    _changed_13464 = glam_release!(_changed_13464, glam_args)
                    __active_13475_size_13528 = glam_size(_active_13475, 0)
                    _hi_13452 = glam_release!(_hi_13452, glam_args)
                    _lo_13451 = glam_release!(_lo_13451, glam_args)
                    __D_bucket_13433_stored_13529 = glam_dimension_size(_D_bucket_13433, 0)
                    __active_13475_est_13530 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                    __active_13475_use_dense_13527 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_da128fad526d45c8b9fe7923b6ef38f8(__D_bucket_13433_stored_13529, __active_13475_size_13528, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_est_13530, __active_13475_use_dense_13527)
                    __D_bucket_13433_stored_13529 = glam_release!(__D_bucket_13433_stored_13529, glam_args)
                    __active_13475_est_13530 = glam_release!(__active_13475_est_13530, glam_args)
                    __active_13475_size_13528 = glam_release!(__active_13475_size_13528, glam_args)
                    if __active_13475_use_dense_13527[]
                        _active_13475 = glam_release!(_active_13475, glam_args)
                        _active_13475 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_bucket_13433_prev_13474, 0), ))
                        __active_13475_nnz_count_13526 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___active_13475_nnz_count_13526_local_15742 = Finch.Scalar{0, Int64}(0)
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_nnz_count_13526, ) = kernel_ed6279d8a7fa4d1c9df74914d78ec2f9(__D_bucket_13433_prev_13474, _D_bucket_13433, __active_13473_alt_13512, __active_13475_alt_13523, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _start_13432, D, _active_13475, __active_13475_nnz_count_13526, ___active_13475_nnz_count_13526_local_15742, finch_size(__D_bucket_13433_prev_13474, 0))
                        ___active_13475_nnz_count_13526_local_15742 = glam_release!(___active_13475_nnz_count_13526_local_15742, glam_args)
                        __active_13475_use_dense_13527 = glam_release!(__active_13475_use_dense_13527, glam_args)
                        __active_13475_stored_13531 = glam_nnz(_active_13475, __active_13475_nnz_count_13526, 0)
                        __active_13475_nnz_count_13526 = glam_release!(__active_13475_nnz_count_13526, glam_args)
                        __active_13475_size_13532 = glam_size(_active_13475, 0)
                        __active_13475_use_dense_13527 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        __active_13475_to_sparse_13533 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_to_sparse_13533, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_19756f2fb12845ff98bdbe36eec31dbe(__active_13475_stored_13531, __active_13475_size_13532, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_use_dense_13527, __active_13475_to_sparse_13533)
                        __active_13475_size_13532 = glam_release!(__active_13475_size_13532, glam_args)
                        __active_13475_stored_13531 = glam_release!(__active_13475_stored_13531, glam_args)
                        if __active_13475_to_sparse_13533[]
                            __active_13475_to_sparse_13533 = glam_release!(__active_13475_to_sparse_13533, glam_args)
                            __active_13475_alt_13523 = glam_release!(__active_13475_alt_13523, glam_args)
                            __active_13475_alt_13523 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13475, 0), ))
                            (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_448e0a88ac0e4538ba600e234f0d9cb6(_active_13475, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_alt_13523, finch_size(_active_13475, 0))
                        else
                            __active_13475_to_sparse_13533 = glam_release!(__active_13475_to_sparse_13533, glam_args)
                        end
                    else
                        __active_13475_alt_13523 = glam_release!(__active_13475_alt_13523, glam_args)
                        __active_13475_alt_13523 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_bucket_13433_prev_13474, 0), ))
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_5959bd50f0a74b00b0e953056b24c7ae(__D_bucket_13433_prev_13474, _D_bucket_13433, __active_13473_alt_13512, __active_13475_use_dense_13527, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_alt_13523, finch_size(__D_bucket_13433_prev_13474, 0))
                    end
                    __active_13475_in_dense_13525 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, __active_13475_use_dense_13527, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_aeb06283bd264cffb34a038f17c5f0da(__active_13475_use_dense_13527, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, __active_13475_in_dense_13525)
                    if __active_13475_use_dense_13527[]
                        __active_13475_use_dense_13527 = glam_release!(__active_13475_use_dense_13527, glam_args)
                        _D_reached_heavy_13455 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13438, 1), ))
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, _D_bucket_13433, _D_reached_heavy_13455, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_201b013b2941488f9f030a4a292df243(_active_13475, _D_bucket_13433, __D_bucket_13433_prev_13474, _G_H_13438, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, _G_L_13435, _active_13473, _bucket_13449, _delta_13431, _start_13432, D, _D_reached_heavy_13455, finch_size(_active_13475, 0), finch_size(_G_H_13438, 1))
                    else
                        __active_13475_use_dense_13527 = glam_release!(__active_13475_use_dense_13527, glam_args)
                        _D_reached_heavy_13455 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_H_13438, 1), ))
                        (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, _D_bucket_13433, _D_reached_heavy_13455, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, ) = kernel_02460b7817804fcba0b3ffcf4e7a97af(__active_13475_alt_13523, _D_bucket_13433, __D_bucket_13433_prev_13474, _G_H_13438, __active_13473_alt_13512, __active_13475_in_dense_13525, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _delta_13431, _start_13432, D, _D_reached_heavy_13455, finch_size(__active_13475_alt_13523, 0), finch_size(_G_H_13438, 1))
                    end
                    _remaining_13450 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    _condition_13457 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __bucket_13449_local_16035 = Finch.Scalar{0, Int64}(0)
                    __start_13432_local_16038 = Finch.Scalar{Inf, Float64}(Inf)
                    __delta_13431_local_16041 = Finch.Scalar{0.0, Float64}(0.0)
                    __remaining_13450_local_16044 = Finch.Scalar{0, Int64}(0)
                    (__D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _bucket_13449, _condition_13457, _delta_13431, _start_13432, D, ) = kernel_1cbbeb1b60444df6b3274be129f9309b(D, _D_reached_heavy_13455, _bucket_13449, _start_13432, _delta_13431, __D_bucket_13433_prev_13474, __active_13473_alt_13512, __active_13475_alt_13523, __active_13475_in_dense_13525, _D_bucket_13433, _G_H_13438, _G_L_13435, _active_13473, _active_13475, _remaining_13450, _condition_13457, __bucket_13449_local_16035, __start_13432_local_16038, __delta_13431_local_16041, __remaining_13450_local_16044, finch_size(D, 0))
                    __bucket_13449_local_16035 = glam_release!(__bucket_13449_local_16035, glam_args)
                    __delta_13431_local_16041 = glam_release!(__delta_13431_local_16041, glam_args)
                    __remaining_13450_local_16044 = glam_release!(__remaining_13450_local_16044, glam_args)
                    __start_13432_local_16038 = glam_release!(__start_13432_local_16038, glam_args)
                    _D_reached_heavy_13455 = glam_release!(_D_reached_heavy_13455, glam_args)
                    _remaining_13450 = glam_release!(_remaining_13450, glam_args)
                end
                _condition_13457 = glam_release!(_condition_13457, glam_args)
                __active_13475_in_alt_13534 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13475_in_alt_13534, D, ) = kernel_82c1b4172d7f4ffab4670038b6b0e2fe(__active_13475_in_dense_13525, D, __active_13475_in_alt_13534)
                __D_bucket_13433_prev_13474 = glam_release!(__D_bucket_13433_prev_13474, glam_args)
                __active_13473_alt_13512 = glam_release!(__active_13473_alt_13512, glam_args)
                __active_13475_alt_13523 = glam_release!(__active_13475_alt_13523, glam_args)
                __active_13475_in_dense_13525 = glam_release!(__active_13475_in_dense_13525, glam_args)
                _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
                _G_H_13438 = glam_release!(_G_H_13438, glam_args)
                _G_L_13435 = glam_release!(_G_L_13435, glam_args)
                _active_13473 = glam_release!(_active_13473, glam_args)
                _active_13475 = glam_release!(_active_13475, glam_args)
                _bucket_13449 = glam_release!(_bucket_13449, glam_args)
                _delta_13431 = glam_release!(_delta_13431, glam_args)
                _start_13432 = glam_release!(_start_13432, glam_args)
                if __active_13475_in_alt_13534[]
                    __active_13475_in_alt_13534 = glam_release!(__active_13475_in_alt_13534, glam_args)
                else
                    __active_13475_in_alt_13534 = glam_release!(__active_13475_in_alt_13534, glam_args)
                end
                break
            end
            _condition_13457 = glam_release!(_condition_13457, glam_args)
            _D_bucket_13433 = glam_release!(_D_bucket_13433, glam_args)
            _G_H_13438 = glam_release!(_G_H_13438, glam_args)
            _G_L_13435 = glam_release!(_G_L_13435, glam_args)
            _bucket_13449 = glam_release!(_bucket_13449, glam_args)
            _delta_13431 = glam_release!(_delta_13431, glam_args)
            _start_13432 = glam_release!(_start_13432, glam_args)
        end
    else
        _condition_13460 = glam_release!(_condition_13460, glam_args)
        _init_arg_13469 = glam_size(D, 0)
        _changed_13467 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_changed_13467, _init_arg_13469, D, G, ) = kernel_61a1025b390046deb762c3ec72cfbc91(_init_arg_13469, D, G, _changed_13467)
        while _changed_13467[]
            _changed_13467 = glam_release!(_changed_13467, glam_args)
            _D_prev_13468 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _D_prev_13476 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            (_D_prev_13468, _D_prev_13476, _init_arg_13469, D, G, ) = kernel_c266aeaca2c84c5aa390edcb9841258a(D, _init_arg_13469, G, _D_prev_13468, _D_prev_13476, finch_size(D, 0))
            _active_13477 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13469[]))), Int(_init_arg_13469[])))
            _init_arg_13469 = glam_release!(_init_arg_13469, glam_args)
            __active_13477_nnz_count_13538 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13477_nnz_count_13538 = glam_release!(__active_13477_nnz_count_13538, glam_args)
            D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
            _changed_13467 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            __changed_13467_local_16100 = Finch.Scalar{false, Bool}(false)
            (_D_prev_13476, _active_13477, _changed_13467, D, G, ) = kernel_969dc51d97b9418ab47bc8b6d111de0f(D, G, _D_prev_13468, _D_prev_13476, _active_13477, D_new, _changed_13467, __changed_13467_local_16100, finch_size(D, 0))
            __changed_13467_local_16100 = glam_release!(__changed_13467_local_16100, glam_args)
            _D_prev_13468 = glam_release!(_D_prev_13468, glam_args)
            D_new = glam_release!(D_new, glam_args)
            _init_arg_13536 = glam_size(_active_13477, 0)
            __active_13477_alt_13535 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13536[]))), Int(_init_arg_13536[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13536[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13536 = glam_release!(_init_arg_13536, glam_args)
            __active_13477_in_dense_13537 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13476, _active_13477, _changed_13467, D, G, ) = kernel_32cc982197434e959df70db927f689d6(__active_13477_alt_13535, _D_prev_13476, _active_13477, _changed_13467, D, G, __active_13477_in_dense_13537)
            while _changed_13467[]
                _changed_13467 = glam_release!(_changed_13467, glam_args)
                _D_prev_13468 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                (__active_13477_alt_13535, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_73b6c95b5cc54b4d8ee7d22da7735d1a(D, __active_13477_alt_13535, _D_prev_13476, _active_13477, G, _D_prev_13468, finch_size(D, 0))
                __active_13477_in_dense_13537 = glam_release!(__active_13477_in_dense_13537, glam_args)
                __active_13477_size_13540 = glam_size(_active_13477, 0)
                _D_stored_13541 = glam_dimension_size(D, 0)
                __active_13477_est_13542 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13477_use_dense_13539 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13477_alt_13535, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_a69b7253277a47c7a7191e27b06cf2e2(_D_stored_13541, __active_13477_size_13540, __active_13477_alt_13535, _D_prev_13468, _D_prev_13476, _active_13477, D, G, __active_13477_est_13542, __active_13477_use_dense_13539)
                __active_13477_est_13542 = glam_release!(__active_13477_est_13542, glam_args)
                __active_13477_size_13540 = glam_release!(__active_13477_size_13540, glam_args)
                _D_stored_13541 = glam_release!(_D_stored_13541, glam_args)
                if __active_13477_use_dense_13539[]
                    _active_13477 = glam_release!(_active_13477, glam_args)
                    _active_13477 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_prev_13476, 0), ))
                    __active_13477_nnz_count_13538 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    ___active_13477_nnz_count_13538_local_16199 = Finch.Scalar{0, Int64}(0)
                    (__active_13477_alt_13535, _D_prev_13468, _D_prev_13476, _active_13477, D, G, __active_13477_nnz_count_13538, ) = kernel_f3b34c4e3e0b4ddfaa301ca8653ec9e5(_D_prev_13476, D, __active_13477_alt_13535, _D_prev_13468, G, _active_13477, __active_13477_nnz_count_13538, ___active_13477_nnz_count_13538_local_16199, finch_size(_D_prev_13476, 0))
                    ___active_13477_nnz_count_13538_local_16199 = glam_release!(___active_13477_nnz_count_13538_local_16199, glam_args)
                    __active_13477_use_dense_13539 = glam_release!(__active_13477_use_dense_13539, glam_args)
                    __active_13477_stored_13543 = glam_nnz(_active_13477, __active_13477_nnz_count_13538, 0)
                    __active_13477_nnz_count_13538 = glam_release!(__active_13477_nnz_count_13538, glam_args)
                    __active_13477_size_13544 = glam_size(_active_13477, 0)
                    __active_13477_use_dense_13539 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13477_to_sparse_13545 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__active_13477_alt_13535, __active_13477_to_sparse_13545, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_a233185b32f54fc1abd80903fe952785(__active_13477_stored_13543, __active_13477_size_13544, __active_13477_alt_13535, _D_prev_13468, _D_prev_13476, _active_13477, D, G, __active_13477_use_dense_13539, __active_13477_to_sparse_13545)
                    __active_13477_size_13544 = glam_release!(__active_13477_size_13544, glam_args)
                    __active_13477_stored_13543 = glam_release!(__active_13477_stored_13543, glam_args)
                    if __active_13477_to_sparse_13545[]
                        __active_13477_to_sparse_13545 = glam_release!(__active_13477_to_sparse_13545, glam_args)
                        __active_13477_alt_13535 = glam_release!(__active_13477_alt_13535, glam_args)
                        __active_13477_alt_13535 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13477, 0), ))
                        (__active_13477_alt_13535, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_0e8968a176334543bcf7eda3a17104f1(_active_13477, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, D, G, __active_13477_alt_13535, finch_size(_active_13477, 0))
                    else
                        __active_13477_to_sparse_13545 = glam_release!(__active_13477_to_sparse_13545, glam_args)
                    end
                else
                    __active_13477_alt_13535 = glam_release!(__active_13477_alt_13535, glam_args)
                    __active_13477_alt_13535 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_prev_13476, 0), ))
                    (__active_13477_alt_13535, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_14879463c7c7418388c99f2de10aab99(_D_prev_13476, D, __active_13477_use_dense_13539, _D_prev_13468, _active_13477, G, __active_13477_alt_13535, finch_size(_D_prev_13476, 0))
                end
                __active_13477_in_dense_13537 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__active_13477_alt_13535, __active_13477_in_dense_13537, __active_13477_use_dense_13539, _D_prev_13468, _D_prev_13476, _active_13477, D, G, ) = kernel_4cf04d36f38a40f3aebf20b7e0b61bb9(__active_13477_use_dense_13539, __active_13477_alt_13535, _D_prev_13468, _D_prev_13476, _active_13477, D, G, __active_13477_in_dense_13537)
                if __active_13477_use_dense_13539[]
                    __active_13477_use_dense_13539 = glam_release!(__active_13477_use_dense_13539, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13468, _D_prev_13476, _active_13477, D, D_new, G, ) = kernel_86e0961537dc41baa913ce389eb82a04(_active_13477, D, _D_prev_13476, G, __active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13468, D_new, finch_size(_active_13477, 0), finch_size(G, 1))
                else
                    __active_13477_use_dense_13539 = glam_release!(__active_13477_use_dense_13539, glam_args)
                    D_new = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    (__active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13468, _D_prev_13476, _active_13477, D, D_new, G, ) = kernel_62157cc3d6e24ac7b066a70b2beffc89(__active_13477_alt_13535, D, _D_prev_13476, G, __active_13477_in_dense_13537, _D_prev_13468, _active_13477, D_new, finch_size(__active_13477_alt_13535, 0), finch_size(G, 1))
                end
                _changed_13467 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __changed_13467_local_16378 = Finch.Scalar{false, Bool}(false)
                (__active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13476, _active_13477, _changed_13467, D, G, ) = kernel_f54b25e523cf4506bbd9b21ff501da36(D, D_new, _D_prev_13468, __active_13477_alt_13535, __active_13477_in_dense_13537, _D_prev_13476, _active_13477, G, _changed_13467, __changed_13467_local_16378, finch_size(D, 0))
                __changed_13467_local_16378 = glam_release!(__changed_13467_local_16378, glam_args)
                _D_prev_13468 = glam_release!(_D_prev_13468, glam_args)
                D_new = glam_release!(D_new, glam_args)
            end
            _changed_13467 = glam_release!(_changed_13467, glam_args)
            __active_13477_in_alt_13546 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__active_13477_in_alt_13546, D, ) = kernel_82c1b4172d7f4ffab4670038b6b0e2fe(__active_13477_in_dense_13537, D, __active_13477_in_alt_13546)
            __active_13477_alt_13535 = glam_release!(__active_13477_alt_13535, glam_args)
            __active_13477_in_dense_13537 = glam_release!(__active_13477_in_dense_13537, glam_args)
            _D_prev_13476 = glam_release!(_D_prev_13476, glam_args)
            _active_13477 = glam_release!(_active_13477, glam_args)
            if __active_13477_in_alt_13546[]
                __active_13477_in_alt_13546 = glam_release!(__active_13477_in_alt_13546, glam_args)
            else
                __active_13477_in_alt_13546 = glam_release!(__active_13477_in_alt_13546, glam_args)
            end
            break
        end
        _changed_13467 = glam_release!(_changed_13467, glam_args)
        _init_arg_13469 = glam_release!(_init_arg_13469, glam_args)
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
