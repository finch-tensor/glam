module Glam_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "source", )

first_arg(x, y...) = x
# Python modes count from the last Julia axis, starting at 0.
finch_size(t, mode) = size(t)[length(size(t)) - mode]

# The value of the 0-d tensor t, which a kernel takes as a Finch.Scalar.
function glam_scalar_value(t)
    val = t.lvl.val
    return isempty(val) ? Finch.fill_value(t) : val[1]
end

# Store the value of the Finch.Scalar s, which a kernel ran on, in the 0-d
# tensor t it stands for.
function glam_scalar_store!(t, s)
    val = t.lvl.val
    isempty(val) ? push!(val, s.val) : (val[1] = s.val)
    return t
end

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
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13757 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13758 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#13758, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_70e9676b32d94e2fbf6f0bda61071c1e_scalars(v0,v1,v2,v3,v4,v5,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v4 .= true
        for v10 = 1:v7
            for v11 = 1:v8
                v4[] &= (0 <= v2[v11,v10])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v0,v3,v2
    end
end)

function kernel_70e9676b32d94e2fbf6f0bda61071c1e(v0, v1, v2, v3, v4, v5, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_70e9676b32d94e2fbf6f0bda61071c1e_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: #delta#13729, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = 1
    Finch.@finch_kernel function kernel_a4942a2cf9d741dc9155da883ce307e9_scalars(v0,v1,v2,v3,v4)
        v2[] := 2.0
        v3 .= Inf
        for v7 = 1:v4
            v3[] <<min>>= v0[v7]
        end
        return v2,v3,v0,v1
    end
end)

function kernel_a4942a2cf9d741dc9155da883ce307e9(v0, v1, v2, v3, v4)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_results = kernel_a4942a2cf9d741dc9155da883ce307e9_scalars(v0, v1, glam_s_v2, glam_s_v3, v4)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#13731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13732 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #ok#13739 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#13756 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13731, #condition#13756, #delta#13729, #init_arg#13732, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{true, Bool}(true)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_4afc346afdc64e37b5d03669876ae631_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= true
        for v12 = 1:v8
            for v13 = 1:v9
                let v14 = v0[v13,v12]
                    v6[] &= Finch.or(isequal(v14,Inf),!((v1[] <= v14)))
                end
            end
        end
        v7 .= false
        v7[] <<Finch.initwrite(false)>>= v6[]
        return v2,v7,v1,v3,v4,v5,v0
    end
end)

function kernel_4afc346afdc64e37b5d03669876ae631(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{true, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_4afc346afdc64e37b5d03669876ae631_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #D_bucket#13731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13744 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13741 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13731, #D_reached#13744, #bucket#13740, #condition#13746, #delta#13729, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0b971b33a8554261a524456479073dd3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        return v0,v1,v6,v8,v2,v3,v4,v5
    end
end)

function kernel_0b971b33a8554261a524456479073dd3(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_results = kernel_0b971b33a8554261a524456479073dd3_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 4
# arguments: #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13768 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_in_dense#13784 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_nnz_count#13785 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_in_dense#13784, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #changed#13768, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G, ##active#13760_nnz_count#13785
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
    Finch.@finch_kernel function kernel_f749a4a6556745b28fbf8eb9d6b0b43b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v17 .= 0
        v13 .= Inf
        for v26 = 1:v18
            let v27 = v3[v26]
                v12[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf)
                v17[] += !isequal(ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf),Inf)
                v13[v26] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v27 >= v10[]),(v27 < v11[])),v27,Inf)
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

function kernel_f749a4a6556745b28fbf8eb9d6b0b43b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{0, Int64}(glam_scalar_value(v17))
    glam_results = kernel_f749a4a6556745b28fbf8eb9d6b0b43b_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 5
# arguments: ##active#13760_stored#13800 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13801 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_size#13799 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_est#13803 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_use_dense#13798 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13798, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_78963719a97e4c0b8d6b3dca5da54820_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_78963719a97e4c0b8d6b3dca5da54820(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_78963719a97e4c0b8d6b3dca5da54820_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 6
# arguments: #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_nnz_count#13797 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G, ###D_reached#13744_new#13767_nnz_count#13797
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_e3766227545d43cfbe4a65d3090d8677_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        v13[v25] <<min>>= (v24 + v1[v25,v23])
                    end
                end
            end
        end
        v14 .= 0
        for v26 = 1:v17
            v14[] += !isequal(v13[v26],Inf)
        end
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_e3766227545d43cfbe4a65d3090d8677(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_e3766227545d43cfbe4a65d3090d8677_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 7
# arguments: ###D_reached#13744_new#13767_stored#13804 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_size#13805 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_use_dense#13798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_to_sparse#13806 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_to_sparse#13806, ###D_reached#13744_new#13767_use_dense#13798, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_38f84a0166244ceab80588b3ba59dfe1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := (v0[] > (0.04 * v1[]))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v2,v17,v16,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_38f84a0166244ceab80588b3ba59dfe1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_38f84a0166244ceab80588b3ba59dfe1_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 8
# arguments: ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_use_dense#13798 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13798, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
    Finch.@finch_kernel function kernel_d3334b6026864ca0978e2775a9cd7231_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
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

function kernel_d3334b6026864ca0978e2775a9cd7231(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_d3334b6026864ca0978e2775a9cd7231_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 9
# arguments: #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_use_dense#13798 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13798, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_1ceb99cb3baf406f8f2a7911bd3cdd8a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_1ceb99cb3baf406f8f2a7911bd3cdd8a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_1ceb99cb3baf406f8f2a7911bd3cdd8a_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 10
# arguments: ###D_reached#13744_new#13767_use_dense#13798 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_08cbcca5ee70494ca8fac852da244e32_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_08cbcca5ee70494ca8fac852da244e32(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_08cbcca5ee70494ca8fac852da244e32_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: ###active#13760_alt#13782_stored#13809 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13810 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_size#13808 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_est#13812 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_use_dense#13807 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13807, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0b29f3c4c66a46cda3dd0fb6a42b758c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v18[] := (v17[] > (0.04 * v3[]))
        return v4,v18,v5,v6,v7,v8,v2,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_0b29f3c4c66a46cda3dd0fb6a42b758c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_0b29f3c4c66a46cda3dd0fb6a42b758c_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_nnz_count#13797 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G, ###D_reached#13744_new#13767_nnz_count#13797
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_6a7001fde62d412daf1f307a3cf5af12_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
        v13 .= Inf
        for v23 = 1:v15
            let v24 = v0[v23]
                if !isequal(v24,Inf)
                    for v25 = 1:v17
                        v13[v25] <<min>>= (v24 + v1[v25,v23])
                    end
                end
            end
        end
        v14 .= 0
        for v26 = 1:v17
            v14[] += !isequal(v13[v26],Inf)
        end
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_6a7001fde62d412daf1f307a3cf5af12(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_6a7001fde62d412daf1f307a3cf5af12_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v17)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 13
# arguments: ###D_reached#13744_new#13767_stored#13813 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_size#13814 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_use_dense#13807 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_to_sparse#13815 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_to_sparse#13815, ###D_reached#13744_new#13767_use_dense#13807, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_38f84a0166244ceab80588b3ba59dfe1

# block kernel 14
# arguments: ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_use_dense#13807 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13807, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_d3334b6026864ca0978e2775a9cd7231

# block kernel 15
# arguments: ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_use_dense#13807 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_use_dense#13807, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_4ea729f78ceb4fe6819fb7be5b9563ba_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v17)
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

function kernel_4ea729f78ceb4fe6819fb7be5b9563ba(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_4ea729f78ceb4fe6819fb7be5b9563ba_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 16
# arguments: ###D_reached#13744_new#13767_use_dense#13807 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_08cbcca5ee70494ca8fac852da244e32

# block kernel 17
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_2f2dc075ceaa48729075a80a22ae7c97_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_2f2dc075ceaa48729075a80a22ae7c97(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_2f2dc075ceaa48729075a80a22ae7c97_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 18
# arguments: ###D_reached#13744_new#13767_stored#13788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_size#13787 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_est#13789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ea64bf0f150d4543bbc21ab831f4d63e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(v0[],v1[])
        v18[] := (v17[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v18,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_ea64bf0f150d4543bbc21ab831f4d63e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_ea64bf0f150d4543bbc21ab831f4d63e_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 19
# arguments: ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_nnz_count#13785 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G, ##active#13760_nnz_count#13785
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_6af88f38a3ce412987aea924c5c17f2e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        v15 .= 0
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        v14[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        v15[] += !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_6af88f38a3ce412987aea924c5c17f2e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_6af88f38a3ce412987aea924c5c17f2e_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 20
# arguments: ##active#13760_stored#13790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_size#13791 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_to_sparse#13792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_to_sparse#13792, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9de06439c0214080a8577dc3af2fbcc4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v3,v4,v5,v6,v18,v17,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_9de06439c0214080a8577dc3af2fbcc4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_9de06439c0214080a8577dc3af2fbcc4_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 21
# arguments: #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_0398727a510b4564b0f81cf65007fad5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_0398727a510b4564b0f81cf65007fad5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_0398727a510b4564b0f81cf65007fad5_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 22
# arguments: ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_fa4bf25f89a34b3d94f40e1774bb8902_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        if !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                            v15[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_fa4bf25f89a34b3d94f40e1774bb8902(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_fa4bf25f89a34b3d94f40e1774bb8902_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 23
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
    Finch.@finch_kernel function kernel_255cc060adb14609924429bb15e37c3c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        for v23 = 1:v15
            v0[v23] <<min>>= v1[v23]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_255cc060adb14609924429bb15e37c3c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_255cc060adb14609924429bb15e37c3c_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 24
# arguments: ###D_reached#13744_new#13767_stored#13788 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_size#13787 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_est#13789 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_ea64bf0f150d4543bbc21ab831f4d63e

# block kernel 25
# arguments: ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_nnz_count#13785 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G, ##active#13760_nnz_count#13785
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
    Finch.@finch_kernel function kernel_f00cce1072714270bd1632be5a684681_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v14 .= Inf
        v15 .= 0
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        v14[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        v15[] += !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_f00cce1072714270bd1632be5a684681(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_f00cce1072714270bd1632be5a684681_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 26
# arguments: ##active#13760_stored#13790 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13760_size#13791 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13760_to_sparse#13792 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_to_sparse#13792, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_9de06439c0214080a8577dc3af2fbcc4

# block kernel 27
# arguments: #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
# reuses kernel_0398727a510b4564b0f81cf65007fad5

# block kernel 28
# arguments: ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_df2c3a3c5bed4e7eafdedc331cc7567d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v24 = 1:v16
            let v25 = v2[v24]
                let v26 = v1[v24]
                    let v27 = v0[v24]
                        if !isequal(ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf),Inf)
                            v15[v24] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v27,Inf),!isequal(v26,ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf))),ifelse(Finch.and((v25 >= v3[]),(v25 < v4[])),v25,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_df2c3a3c5bed4e7eafdedc331cc7567d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_df2c3a3c5bed4e7eafdedc331cc7567d_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 29
# arguments: ##active#13760_use_dense#13786 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_in_dense#13784 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_in_dense#13784, ##active#13760_use_dense#13786, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_1e8131f8e4374fd3a5d52680636ca6c8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_1e8131f8e4374fd3a5d52680636ca6c8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_1e8131f8e4374fd3a5d52680636ca6c8_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 30
# arguments: #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13760_in_dense#13784 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_in_dense#13784, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #changed#13768, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_a21ba9cd13f24f6b9ad7740720b1d46e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v25 = 1:v17
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(v27,Inf)
                        v4[v25] := ifelse(Finch.and((v26 >= v2[]),(v26 < v3[])),v26,Inf)
                    end
                    v16[] |= !isequal(v27,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_a21ba9cd13f24f6b9ad7740720b1d46e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_a21ba9cd13f24f6b9ad7740720b1d46e_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 31
# arguments: ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13742 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13743 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13731_prev#13759 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_in_dense#13784 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13760 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13768 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_bucket#13731_prev#13759, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_in_dense#13784, #G_stored#13802, #G_stored#13811, #active#13760, #bucket#13740, #changed#13768, #delta#13729, #hi#13743, #lo#13742, #start#13730, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_35e640fba6954c329b9614a2dc4259a5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= false
        for v25 = 1:v17
            let v26 = v1[v25]
                let v27 = v0[v25]
                    if !isequal(v27,Inf)
                        v4[v25] := ifelse(Finch.and((v26 >= v2[]),(v26 < v3[])),v26,Inf)
                    end
                    v16[] |= !isequal(v27,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_35e640fba6954c329b9614a2dc4259a5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_35e640fba6954c329b9614a2dc4259a5_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 32
# arguments: ##active#13760_in_dense#13784 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13760_in_alt#13793 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_dense#13796, ##D_reached#13744_new#13767, ##active#13760_alt#13782, ##active#13760_in_alt#13793, #G_stored#13802, #G_stored#13811, #bucket#13740, #delta#13729, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0849c84166ef46ab9fcb909ae9aa4568_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_0849c84166ef46ab9fcb909ae9aa4568(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_0849c84166ef46ab9fcb909ae9aa4568_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 33
# arguments: ###D_reached#13744_new#13767_in_dense#13796 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13744_new#13767_in_alt#13816 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ###D_reached#13744_new#13767_in_alt#13816, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #bucket#13740, #delta#13729, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7512e8464c6b4255b112d9f4124151da_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_7512e8464c6b4255b112d9f4124151da(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7512e8464c6b4255b112d9f4124151da_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 34
# arguments: ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13744_new#13767_nnz_count#13797 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13744_new#13767_alt#13794, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #bucket#13740, #delta#13729, #start#13730, D, G, ###D_reached#13744_new#13767_nnz_count#13797
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_914481dbec6d4c558e136e08e39c1713_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v17 = 1:v11
            let v18 = v0[v17]
                v9[v17] <<Finch.initwrite(Inf)>>= v18
                v10[] += !isequal(v18,Inf)
            end
        end
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

function kernel_914481dbec6d4c558e136e08e39c1713(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_914481dbec6d4c558e136e08e39c1713_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 35
# arguments: #bucket#13740 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13744_new#13767_alt#13794 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13744_new#13767 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13760_alt#13782 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13802 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13811 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#13741 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13746 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13744_new#13767_alt#13794, ##D_reached#13744_new#13767, ##active#13760_alt#13782, #G_stored#13802, #G_stored#13811, #bucket#13740, #condition#13746, #delta#13729, #start#13730, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_4c8398f09fdc4a818b39e866322ad407_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v0[] += 1
        v10 .= 0
        for v18 = 1:v12
            let v19 = v1[v18]
                v10[] += Finch.and((v19 >= (v2[] + (v0[] * v3[]))),!isequal(v19,Inf))
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

function kernel_4c8398f09fdc4a818b39e866322ad407(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4c8398f09fdc4a818b39e866322ad407_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 36
# arguments: #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#13732 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: #D_bucket#13731, #G_H#13736, #G_L#13733, #delta#13729, #init_arg#13732, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_f58236aea5c04d4e996b6c4d01762c7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v6 .= Inf
        v7 .= Inf
        for v16 = 1:v8
            for v17 = 1:v9
                let v18 = v1[v17,v16]
                    if !isequal(ifelse(!((v0[] <= v18)),v18,Inf),Inf)
                        v6[v17,v16] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v18)),v18,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v18),v18,Inf),Inf)
                        v7[v17,v16] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v18),v18,Inf)
                    end
                end
            end
        end
        return v2,v7,v6,v0,v3,v4,v5
    end
end)

function kernel_f58236aea5c04d4e996b6c4d01762c7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_results = kernel_f58236aea5c04d4e996b6c4d01762c7d_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, v9)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    return map(x -> x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 37
# arguments: #D_bucket#13731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached#13751 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#13748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#13731, #D_reached#13751, #G_H#13736, #G_L#13733, #bucket#13747, #condition#13755, #delta#13729, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5b1c20b58acd4388a15a1b7632d74b8b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        return v0,v1,v2,v3,v7,v9,v4,v5,v6
    end
end)

function kernel_5b1c20b58acd4388a15a1b7632d74b8b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_5b1c20b58acd4388a15a1b7632d74b8b_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 38
# arguments: #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13773 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13762_in_dense#13819 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13762_nnz_count#13820 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_in_dense#13819, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #changed#13773, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ##active#13762_nnz_count#13820
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
    Finch.@finch_kernel function kernel_e3ef4398b9d94875b684375e0a2f5edd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v18 .= 0
        v14 .= Inf
        for v29 = 1:v19
            let v30 = v3[v29]
                v13[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf)
                v18[] += !isequal(ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf),Inf)
                v14[v29] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v30 >= v11[]),(v30 < v12[])),v30,Inf)
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

function kernel_e3ef4398b9d94875b684375e0a2f5edd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{0, Int64}(glam_scalar_value(v18))
    glam_results = kernel_e3ef4398b9d94875b684375e0a2f5edd_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 39
# arguments: ##active#13762_stored#13835 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_size#13836 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_size#13834 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_est#13838 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_use_dense#13833 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13833, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c0ed22cba4b347c88a9eed489b7bfdc4_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v2,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_c0ed22cba4b347c88a9eed489b7bfdc4(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_c0ed22cba4b347c88a9eed489b7bfdc4_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 40
# arguments: #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_nnz_count#13832 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ###D_reached#13751_new#13772_nnz_count#13832
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_747545828fa7408d8373df1a6d5be999_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        v14[v28] <<min>>= (v27 + v1[v28,v26])
                    end
                end
            end
        end
        v15 .= 0
        for v29 = 1:v18
            v15[] += !isequal(v14[v29],Inf)
        end
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_747545828fa7408d8373df1a6d5be999(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_747545828fa7408d8373df1a6d5be999_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 41
# arguments: ###D_reached#13751_new#13772_stored#13839 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_size#13840 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_use_dense#13833 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_to_sparse#13841 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_to_sparse#13841, ###D_reached#13751_new#13772_use_dense#13833, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_532ac32670454025995a153b125e9a38_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := (v0[] > (0.04 * v1[]))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v2,v18,v17,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_532ac32670454025995a153b125e9a38(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_532ac32670454025995a153b125e9a38_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_use_dense#13833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13833, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
    Finch.@finch_kernel function kernel_4dfd47a90390469bbef822d78d171648_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    v15[v26] <<Finch.initwrite(Inf)>>= v27
                end
            end
        end
        return v15,v1,v2,v0,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_4dfd47a90390469bbef822d78d171648(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_4dfd47a90390469bbef822d78d171648_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 43
# arguments: #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13751_new#13772_use_dense#13833 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13833, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_305ac7c362814573b89a670ef41e2ef1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v7,v8,v1,v0,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_305ac7c362814573b89a670ef41e2ef1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_305ac7c362814573b89a670ef41e2ef1_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 44
# arguments: ###D_reached#13751_new#13772_use_dense#13833 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_bec2d1fa993342dcacd11b6e8b29b47d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_bec2d1fa993342dcacd11b6e8b29b47d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_bec2d1fa993342dcacd11b6e8b29b47d_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 45
# arguments: ###active#13762_alt#13817_stored#13844 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_size#13845 :: FiberTensorFType(ElementLevelFType(fv=0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_size#13843 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_est#13847 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_use_dense#13842 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13842, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fad80efeae5f4110a150a7fdd3d7a2d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v19[] := (v18[] > (0.04 * v3[]))
        return v4,v19,v5,v6,v7,v2,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_fad80efeae5f4110a150a7fdd3d7a2d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_fad80efeae5f4110a150a7fdd3d7a2d3_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 46
# arguments: ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_nnz_count#13832 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ###D_reached#13751_new#13772_nnz_count#13832
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_45089b92e8664f65a3a5d6c18723e9d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v14 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        v14[v28] <<min>>= (v27 + v1[v28,v26])
                    end
                end
            end
        end
        v15 .= 0
        for v29 = 1:v18
            v15[] += !isequal(v14[v29],Inf)
        end
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_45089b92e8664f65a3a5d6c18723e9d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_45089b92e8664f65a3a5d6c18723e9d0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v18)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 47
# arguments: ###D_reached#13751_new#13772_stored#13848 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_size#13849 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_use_dense#13842 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_to_sparse#13850 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_to_sparse#13850, ###D_reached#13751_new#13772_use_dense#13842, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_532ac32670454025995a153b125e9a38

# block kernel 48
# arguments: ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_use_dense#13842 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13842, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_4dfd47a90390469bbef822d78d171648

# block kernel 49
# arguments: ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#13751_new#13772_use_dense#13842 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_use_dense#13842, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_9a0851e082d6437dbafc8a67495a2de1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v15 .= Inf
        for v26 = 1:v16
            let v27 = v0[v26]
                if !isequal(v27,Inf)
                    for v28 = 1:v18
                        let v29 = v1[v28,v26]
                            if !isequal((v27 + v29),Inf)
                                v15[v28] <<min>>= (v27 + v29)
                            end
                        end
                    end
                end
            end
        end
        return v15,v2,v3,v4,v5,v6,v0,v7,v1,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_9a0851e082d6437dbafc8a67495a2de1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_9a0851e082d6437dbafc8a67495a2de1_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 50
# arguments: ###D_reached#13751_new#13772_use_dense#13842 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_bec2d1fa993342dcacd11b6e8b29b47d

# block kernel 51
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
    Finch.@finch_kernel function kernel_90a2a44f038f441cb9ebcbf2b4750a6a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_90a2a44f038f441cb9ebcbf2b4750a6a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_90a2a44f038f441cb9ebcbf2b4750a6a_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 52
# arguments: ###D_reached#13751_new#13772_stored#13823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_size#13822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_est#13824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5fc87b39eacc49edaaea82ee954bc2d1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min(v0[],v1[])
        v19[] := (v18[] > (0.04 * v1[]))
        return v2,v3,v4,v5,v6,v7,v8,v19,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_5fc87b39eacc49edaaea82ee954bc2d1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_5fc87b39eacc49edaaea82ee954bc2d1_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 53
# arguments: ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_nnz_count#13820 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ##active#13762_nnz_count#13820
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_25fb4f292dbf46f0aa8caeaeac96d0dc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        v16 .= 0
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v15[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        v16[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_25fb4f292dbf46f0aa8caeaeac96d0dc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_25fb4f292dbf46f0aa8caeaeac96d0dc_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 54
# arguments: ##active#13762_stored#13825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_size#13826 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13762_to_sparse#13827 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_to_sparse#13827, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_aecd578db95a4061b8df7ccf8531a257_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := (v0[] > (0.04 * v1[]))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v2,v3,v4,v5,v6,v7,v8,v19,v18,v9,v10,v11,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_aecd578db95a4061b8df7ccf8531a257(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_aecd578db95a4061b8df7ccf8531a257_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 55
# arguments: #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_211a731f2e3b411d9e3566d2591e9df9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                if !isequal(v28,Inf)
                    v16[v27] <<Finch.initwrite(Inf)>>= v28
                end
            end
        end
        return v1,v2,v3,v4,v5,v6,v16,v7,v8,v9,v0,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_211a731f2e3b411d9e3566d2591e9df9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_211a731f2e3b411d9e3566d2591e9df9_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 56
# arguments: ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_760a3bba7c24414d9fb69700a7d8c926_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        if !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                            v16[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_760a3bba7c24414d9fb69700a7d8c926(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_760a3bba7c24414d9fb69700a7d8c926_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 57
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
    Finch.@finch_kernel function kernel_6e26710aad1349b8a33f1f3110bbbf79_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v26 = 1:v16
            v0[v26] <<min>>= v1[v26]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_6e26710aad1349b8a33f1f3110bbbf79(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_6e26710aad1349b8a33f1f3110bbbf79_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 58
# arguments: ###D_reached#13751_new#13772_stored#13823 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_size#13822 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_est#13824 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_5fc87b39eacc49edaaea82ee954bc2d1

# block kernel 59
# arguments: ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_nnz_count#13820 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ##active#13762_nnz_count#13820
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
    Finch.@finch_kernel function kernel_f146dd65218245919de8fb1ea7c197ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        v16 .= 0
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        v15[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        v16[] += !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_f146dd65218245919de8fb1ea7c197ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_f146dd65218245919de8fb1ea7c197ae_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 60
# arguments: ##active#13762_stored#13825 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_size#13826 :: FiberTensorFType(ElementLevelFType(fv=0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13762_to_sparse#13827 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_to_sparse#13827, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_aecd578db95a4061b8df7ccf8531a257

# block kernel 61
# arguments: #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
# reuses kernel_211a731f2e3b411d9e3566d2591e9df9

# block kernel 62
# arguments: ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v17 = 1
    Finch.@finch_kernel function kernel_d21387b31d224ca1b4039f535ede8f1f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16 .= Inf
        for v27 = 1:v17
            let v28 = v2[v27]
                let v29 = v1[v27]
                    let v30 = v0[v27]
                        if !isequal(ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf),Inf)
                            v16[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v30,Inf),!isequal(v29,ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf))),ifelse(Finch.and((v28 >= v3[]),(v28 < v4[])),v28,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_d21387b31d224ca1b4039f535ede8f1f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_d21387b31d224ca1b4039f535ede8f1f_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 63
# arguments: ##active#13762_use_dense#13821 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_in_dense#13819 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_in_dense#13819, ##active#13762_use_dense#13821, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_55aab3bc241643f3848440bf7b43f8f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_55aab3bc241643f3848440bf7b43f8f0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_55aab3bc241643f3848440bf7b43f8f0_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 64
# arguments: #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13762_in_dense#13819 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_in_dense#13819, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #changed#13773, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
    Finch.@finch_kernel function kernel_5544887a9dcd4d0e8b882f70ba1c3de3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v2[]),(v29 < v3[])),v29,Inf)
                    end
                    v17[] |= !isequal(v30,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_5544887a9dcd4d0e8b882f70ba1c3de3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_5544887a9dcd4d0e8b882f70ba1c3de3_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 65
# arguments: ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#13731_prev#13761 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_in_dense#13819 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13762 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#13773 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_bucket#13731_prev#13761, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_in_dense#13819, #G_H#13736, #G_L#13733, #active#13762, #bucket#13747, #changed#13773, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
    Finch.@finch_kernel function kernel_87f695657d2e48dfae3c06cafb54c15d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17 .= false
        for v28 = 1:v18
            let v29 = v1[v28]
                let v30 = v0[v28]
                    if !isequal(v30,Inf)
                        v4[v28] := ifelse(Finch.and((v29 >= v2[]),(v29 < v3[])),v29,Inf)
                    end
                    v17[] |= !isequal(v30,Inf)
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_87f695657d2e48dfae3c06cafb54c15d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_87f695657d2e48dfae3c06cafb54c15d_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 66
# arguments: ##active#13762_in_dense#13819 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13762_in_alt#13828 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_dense#13831, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, ##active#13762_in_alt#13828, #G_H#13736, #G_L#13733, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6be469b6c24a49979d66169bc6771d44_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_6be469b6c24a49979d66169bc6771d44(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_6be469b6c24a49979d66169bc6771d44_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 67
# arguments: ###D_reached#13751_new#13772_in_dense#13831 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_in_alt#13851 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ###D_reached#13751_new#13772_in_alt#13851, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_64bacb74bef64cb390d5a12b67b05dd3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_64bacb74bef64cb390d5a12b67b05dd3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_64bacb74bef64cb390d5a12b67b05dd3_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 68
# arguments: ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ###D_reached#13751_new#13772_nnz_count#13832 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#13751_new#13772_alt#13829, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #bucket#13747, #delta#13729, #hi#13750, #lo#13749, #start#13730, D, ###D_reached#13751_new#13772_nnz_count#13832
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
    Finch.@finch_kernel function kernel_d841c8d2223c448092d5b1ac2695f023_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v12 .= Inf
        v13 .= 0
        for v22 = 1:v14
            let v23 = v0[v22]
                v12[v22] <<Finch.initwrite(Inf)>>= v23
                v13[] += !isequal(v23,Inf)
            end
        end
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_d841c8d2223c448092d5b1ac2695f023(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_d841c8d2223c448092d5b1ac2695f023_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 69
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #lo#13749 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#13750 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#13736 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#13747 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#13730 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#13729 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#13751_new#13772_alt#13829 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_reached#13751_new#13772 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##G_L#13733_stored#13837 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#13733_stored#13846 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13762_alt#13817 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_L#13733 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#13731 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_reached_heavy#13753 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #remaining#13748 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#13755 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#13751_new#13772_alt#13829, ##D_reached#13751_new#13772, ##G_L#13733_stored#13837, ##G_L#13733_stored#13846, ##active#13762_alt#13817, #G_H#13736, #G_L#13733, #bucket#13747, #condition#13755, #delta#13729, #start#13730, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v14 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
    Finch.@finch_kernel function kernel_d36a7be601984ccab94e8d6915a4221b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v13 .= Inf
        for v27 = 1:v17
            let v28 = v0[v27]
                v13[v27] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v28 >= v1[]),(v28 < v2[])),v28,Inf)
            end
        end
        v14 .= Inf
        for v29 = 1:v17
            let v30 = v13[v29]
                if !isequal(v30,Inf)
                    for v31 = 1:v17
                        let v32 = v3[v31,v29]
                            if !isequal((v30 + v32),Inf)
                                v14[v31] <<min>>= (v30 + v32)
                            end
                        end
                    end
                end
            end
        end
        for v33 = 1:v17
            v0[v33] <<min>>= v14[v33]
        end
        v4[] += 1
        v15 .= 0
        for v34 = 1:v17
            let v35 = v0[v34]
                v15[] += Finch.and((v35 >= (v5[] + (v4[] * v6[]))),!isequal(v35,Inf))
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

function kernel_d36a7be601984ccab94e8d6915a4221b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_d36a7be601984ccab94e8d6915a4221b_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 70
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13766_nnz_count#13855 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#13765, #active#13766, D, D_new, G, ##active#13766_nnz_count#13855
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
    Finch.@finch_kernel function kernel_0a8cbe7d738d48608474644b62338218_scalars(v0,v1,v2,v3,v4,v5,v6)
        v3 .= Inf
        v5 .= 0
        v4 .= Inf
        for v12 = 1:v6
            let v13 = v0[v12]
                v3[v12] <<Finch.initwrite(Inf)>>= v13
                v5[] += !isequal(v13,Inf)
                v4[v12] <<Finch.initwrite(Inf)>>= v13
            end
        end
        return v4,v3,v0,v1,v2,v5
    end
end)

function kernel_0a8cbe7d738d48608474644b62338218(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_0a8cbe7d738d48608474644b62338218_scalars(v0, v1, v2, v3, v4, glam_s_v5, v6)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 71
# arguments: #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_new_new#13777, #D_prev#13765, #active#13766, #changed#13778, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c6286580ac9f40818d951fa8e130f082_scalars(v0,v1,v2,v3,v4,v5)
        v5[] := true
        return v0,v1,v2,v5,v3,v4
    end
end)

function kernel_c6286580ac9f40818d951fa8e130f082(v0, v1, v2, v3, v4, v5)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_c6286580ac9f40818d951fa8e130f082_scalars(v0, v1, v2, v3, v4, glam_s_v5)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 72
# arguments: ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13778 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##active#13766_alt#13852, ##active#13766_in_dense#13854, #D_new_new#13777, #D_prev#13765, #active#13766, #changed#13778, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28c200e0fc4e4b5f883139b26c149702_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v7[] := true
        return v0,v7,v1,v2,v3,v4,v5,v6
    end
end)

function kernel_28c200e0fc4e4b5f883139b26c149702(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_results = kernel_28c200e0fc4e4b5f883139b26c149702_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 73
# arguments: ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#13778 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_in_dense#13854, #D_new_new#13777, #D_prev#13765, #active#13766, #changed#13778, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7e04adf162874a95be2741bd78dbb423_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_7e04adf162874a95be2741bd78dbb423(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_7e04adf162874a95be2741bd78dbb423_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 74
# arguments: ##active#13766_stored#13871 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13872 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_size#13870 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_est#13874 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_use_dense#13869 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13869, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4a35be3797604c78b55a22816ecbf469_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v2,v8,v9,v10,v11
    end
end)

function kernel_4a35be3797604c78b55a22816ecbf469(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_4a35be3797604c78b55a22816ecbf469_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 75
# arguments: #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_nnz_count#13868 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13777_alt#13865, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G, ##D_new_new#13777_nnz_count#13868
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_58f3eb928b244f1f87b324e9f9ba2397_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_58f3eb928b244f1f87b324e9f9ba2397(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_58f3eb928b244f1f87b324e9f9ba2397_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 76
# arguments: ##D_new_new#13777_stored#13875 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_size#13876 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_use_dense#13869 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_to_sparse#13877 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_to_sparse#13877, ##D_new_new#13777_use_dense#13869, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_3fde7381318d48168c9afb85199afc17_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * v1[]))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v12,v11,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_3fde7381318d48168c9afb85199afc17(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_3fde7381318d48168c9afb85199afc17_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 77
# arguments: #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_use_dense#13869 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13869, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
    Finch.@finch_kernel function kernel_1eeb7363e6c247c0984cd2db60baf4a3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_1eeb7363e6c247c0984cd2db60baf4a3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_1eeb7363e6c247c0984cd2db60baf4a3_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 78
# arguments: #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_use_dense#13869 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13869, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_592fcb1eeee54f50a587f3944509ae1b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_592fcb1eeee54f50a587f3944509ae1b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_592fcb1eeee54f50a587f3944509ae1b_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 79
# arguments: ##D_new_new#13777_use_dense#13869 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a47f654f2b304d30bcfbbd5adef9e511_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_a47f654f2b304d30bcfbbd5adef9e511(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_a47f654f2b304d30bcfbbd5adef9e511_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 80
# arguments: ###active#13766_alt#13852_stored#13880 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_size#13881 :: FiberTensorFType(ElementLevelFType(fv=0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_size#13879 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_est#13883 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_use_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13878, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0, Int64}(0)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b71cde482a6d479fa52cd0772e578562_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min((max(min(v0[],v1[]),1) * max(v2[],1)),v3[])
        v13[] := (v12[] > (0.04 * v3[]))
        return v4,v13,v5,v6,v7,v8,v2,v9,v10,v11
    end
end)

function kernel_b71cde482a6d479fa52cd0772e578562(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_b71cde482a6d479fa52cd0772e578562_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 81
# arguments: ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_nnz_count#13868 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13777_alt#13865, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G, ##D_new_new#13777_nnz_count#13868
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_60231e5a6ec04998b67a01251f993e84_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
        v8 .= Inf
        for v18 = 1:v10
            let v19 = v0[v18]
                if !isequal(v19,Inf)
                    for v20 = 1:v12
                        v8[v20] <<min>>= (v19 + v1[v20,v18])
                    end
                end
            end
        end
        v9 .= 0
        for v21 = 1:v12
            v9[] += !isequal(v8[v21],Inf)
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_60231e5a6ec04998b67a01251f993e84(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_60231e5a6ec04998b67a01251f993e84_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 82
# arguments: ##D_new_new#13777_stored#13884 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_size#13885 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_use_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_to_sparse#13886 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_to_sparse#13886, ##D_new_new#13777_use_dense#13878, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_3fde7381318d48168c9afb85199afc17

# block kernel 83
# arguments: #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_use_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13878, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_1eeb7363e6c247c0984cd2db60baf4a3

# block kernel 84
# arguments: ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_use_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_use_dense#13878, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v10 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_d8572711e3294d2c8997faa586486dc6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_d8572711e3294d2c8997faa586486dc6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_d8572711e3294d2c8997faa586486dc6_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 85
# arguments: ##D_new_new#13777_use_dense#13878 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_a47f654f2b304d30bcfbbd5adef9e511

# block kernel 86
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_fcb361f612244924a14f8787aa64be4e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_fcb361f612244924a14f8787aa64be4e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_fcb361f612244924a14f8787aa64be4e_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 87
# arguments: #D_stored#13858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_stored#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_size#13857 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_est#13860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_255a3699240f41ab83e9d2c1727bbd71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v13[] := min(min(v0[],v1[]),v2[])
        v14[] := (v13[] > (0.04 * v2[]))
        return v3,v4,v5,v14,v6,v7,v8,v9,v10,v11,v12
    end
end)

function kernel_255a3699240f41ab83e9d2c1727bbd71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_255a3699240f41ab83e9d2c1727bbd71_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    return map(x -> x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 88
# arguments: #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13766_nnz_count#13855 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G, ##active#13766_nnz_count#13855
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_76a2b5dbd3b94b2aaaac73eb59a860c6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_76a2b5dbd3b94b2aaaac73eb59a860c6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_76a2b5dbd3b94b2aaaac73eb59a860c6_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 89
# arguments: ##active#13766_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_size#13862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_to_sparse#13863 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_to_sparse#13863, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_94d7c4c3d9e14334aaf49e7f79825152_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := (v0[] > (0.04 * v1[]))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v2,v3,v4,v13,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_94d7c4c3d9e14334aaf49e7f79825152(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_94d7c4c3d9e14334aaf49e7f79825152_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 90
# arguments: #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_9f6f3a8188184322a8217289c44970c0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_9f6f3a8188184322a8217289c44970c0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_9f6f3a8188184322a8217289c44970c0_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 91
# arguments: #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_bd2cf9b7b4be405994d90aadeb0825e0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_bd2cf9b7b4be405994d90aadeb0825e0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_bd2cf9b7b4be405994d90aadeb0825e0_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 92
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
    Finch.@finch_kernel function kernel_7e01d4761de04f0b87ddc231e7f69c54_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_7e01d4761de04f0b87ddc231e7f69c54(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_7e01d4761de04f0b87ddc231e7f69c54_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: #D_stored#13858 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#13777_stored#13859 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_size#13857 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_est#13860 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_255a3699240f41ab83e9d2c1727bbd71

# block kernel 94
# arguments: ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13766_nnz_count#13855 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G, ##active#13766_nnz_count#13855
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
    Finch.@finch_kernel function kernel_c6e2274fcac24f03b4065ec0efc10197_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v9 .= Inf
        v10 .= 0
        for v19 = 1:v11
            let v20 = v2[v19]
                let v21 = v1[v19]
                    let v22 = v0[v19]
                        v9[v19] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf)
                        v10[] += !isequal(ifelse(Finch.and(!isequal(v22,Inf),!isequal(v21,v20)),v20,Inf),Inf)
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_c6e2274fcac24f03b4065ec0efc10197(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c6e2274fcac24f03b4065ec0efc10197_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: ##active#13766_stored#13861 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#13766_size#13862 :: FiberTensorFType(ElementLevelFType(fv=0)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_to_sparse#13863 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_to_sparse#13863, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_94d7c4c3d9e14334aaf49e7f79825152

# block kernel 96
# arguments: #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
# reuses kernel_9f6f3a8188184322a8217289c44970c0

# block kernel 97
# arguments: ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v11 = 1
    Finch.@finch_kernel function kernel_8d083d8e35444e488122da6a34d8bb2c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_8d083d8e35444e488122da6a34d8bb2c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_8d083d8e35444e488122da6a34d8bb2c_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 98
# arguments: ##active#13766_use_dense#13856 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_in_dense#13854, ##active#13766_use_dense#13856, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_179a1e9c62da46f791e701cdf88cc820_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_179a1e9c62da46f791e701cdf88cc820(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_179a1e9c62da46f791e701cdf88cc820_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 99
# arguments: #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_in_dense#13854, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, #changed#13778, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_525c50c3665b498c889414c0405b4086_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_525c50c3665b498c889414c0405b4086(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_525c50c3665b498c889414c0405b4086_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: ##active#13766_alt#13852 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#13765 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_alt#13865 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#13777 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#13873 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#13882 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#13766 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#13778 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_alt#13865, ##D_new_new#13777_in_dense#13867, ##active#13766_alt#13852, ##active#13766_in_dense#13854, #D_new_new#13777, #D_prev#13765, #G_stored#13873, #G_stored#13882, #active#13766, #changed#13778, D, G
eval(let
        v0 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
    Finch.@finch_kernel function kernel_b9981199b15349f488147d2fcbec3814_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11 .= false
        for v20 = 1:v12
            let v21 = v0[v20]
                if !isequal(v21,Inf)
                    v2[v20] := v1[v20]
                end
                v11[] |= !isequal(v21,Inf)
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_b9981199b15349f488147d2fcbec3814(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_b9981199b15349f488147d2fcbec3814_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 101
# arguments: ##active#13766_in_dense#13854 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#13766_in_alt#13864 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_in_dense#13867, ##active#13766_in_alt#13864, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b1a4f02982d94f6b9440d510cbede3ec_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_b1a4f02982d94f6b9440d510cbede3ec(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_b1a4f02982d94f6b9440d510cbede3ec_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 102
# arguments: ##D_new_new#13777_in_dense#13867 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#13777_in_alt#13887 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#13777_in_alt#13887, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e6c6baadc7304a80a4fdaa0598a3d097_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_e6c6baadc7304a80a4fdaa0598a3d097(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_e6c6baadc7304a80a4fdaa0598a3d097_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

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
    local nG0, D, D_new, _ok_13757, _condition_13758, _delta_13729, _start_13730, _init_arg_13732, _D_bucket_13731, _ok_13739, _condition_13756, _D_reached_13744, _bucket_13740, _remaining_13741, _condition_13746, _init_arg_13769, _active_13760, __active_13760_nnz_count_13785, _init_arg_13771, __D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, _init_arg_13783, __active_13760_alt_13782, _init_arg_13795, ___D_reached_13744_new_13767_alt_13794, _G_stored_13802, _G_stored_13811, _lo_13742, _hi_13743, __D_bucket_13731_prev_13759, _changed_13768, __active_13760_in_dense_13784, ___D_reached_13744_new_13767_in_dense_13796, ___D_reached_13744_new_13767_size_13799, __active_13760_stored_13800, _G_size_13801, ___D_reached_13744_new_13767_est_13803, ___D_reached_13744_new_13767_use_dense_13798, ___D_reached_13744_new_13767_stored_13804, ___D_reached_13744_new_13767_size_13805, ___D_reached_13744_new_13767_to_sparse_13806, ___D_reached_13744_new_13767_size_13808, ___active_13760_alt_13782_stored_13809, _G_size_13810, ___D_reached_13744_new_13767_est_13812, ___D_reached_13744_new_13767_use_dense_13807, ___D_reached_13744_new_13767_stored_13813, ___D_reached_13744_new_13767_size_13814, ___D_reached_13744_new_13767_to_sparse_13815, __active_13760_size_13787, ___D_reached_13744_new_13767_stored_13788, __active_13760_est_13789, __active_13760_use_dense_13786, __active_13760_stored_13790, __active_13760_size_13791, __active_13760_to_sparse_13792, __active_13760_in_alt_13793, ___D_reached_13744_new_13767_in_alt_13816, _G_L_13733, _G_H_13736, _D_reached_13751, _bucket_13747, _remaining_13748, _condition_13755, _init_arg_13774, _active_13762, __active_13762_nnz_count_13820, _init_arg_13776, __D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, _init_arg_13818, __active_13762_alt_13817, _init_arg_13830, ___D_reached_13751_new_13772_alt_13829, __G_L_13733_stored_13837, __G_L_13733_stored_13846, _lo_13749, _hi_13750, __D_bucket_13731_prev_13761, _changed_13773, __active_13762_in_dense_13819, ___D_reached_13751_new_13772_in_dense_13831, ___D_reached_13751_new_13772_size_13834, __active_13762_stored_13835, __G_L_13733_size_13836, ___D_reached_13751_new_13772_est_13838, ___D_reached_13751_new_13772_use_dense_13833, ___D_reached_13751_new_13772_stored_13839, ___D_reached_13751_new_13772_size_13840, ___D_reached_13751_new_13772_to_sparse_13841, ___D_reached_13751_new_13772_size_13843, ___active_13762_alt_13817_stored_13844, __G_L_13733_size_13845, ___D_reached_13751_new_13772_est_13847, ___D_reached_13751_new_13772_use_dense_13842, ___D_reached_13751_new_13772_stored_13848, ___D_reached_13751_new_13772_size_13849, ___D_reached_13751_new_13772_to_sparse_13850, __active_13762_size_13822, ___D_reached_13751_new_13772_stored_13823, __active_13762_est_13824, __active_13762_use_dense_13821, __active_13762_stored_13825, __active_13762_size_13826, __active_13762_to_sparse_13827, __active_13762_in_alt_13828, ___D_reached_13751_new_13772_in_alt_13851, _D_reached_heavy_13753, _active_13766, _D_prev_13765, __active_13766_nnz_count_13855, _init_arg_13781, _D_new_new_13777, __D_new_new_13777_nnz_count_13868, _changed_13778, _init_arg_13853, __active_13766_alt_13852, __active_13766_in_dense_13854, _init_arg_13866, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, _G_stored_13873, _G_stored_13882, __D_new_new_13777_size_13870, __active_13766_stored_13871, _G_size_13872, __D_new_new_13777_est_13874, __D_new_new_13777_use_dense_13869, __D_new_new_13777_stored_13875, __D_new_new_13777_size_13876, __D_new_new_13777_to_sparse_13877, __D_new_new_13777_size_13879, ___active_13766_alt_13852_stored_13880, _G_size_13881, __D_new_new_13777_est_13883, __D_new_new_13777_use_dense_13878, __D_new_new_13777_stored_13884, __D_new_new_13777_size_13885, __D_new_new_13777_to_sparse_13886, __active_13766_size_13857, _D_stored_13858, __D_new_new_13777_stored_13859, __active_13766_est_13860, __active_13766_use_dense_13856, __active_13766_stored_13861, __active_13766_size_13862, __active_13766_to_sparse_13863, __active_13766_in_alt_13864, __D_new_new_13777_in_alt_13887
    glam_args = (G, source, )
    nG0 = glam_size(G, 0)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(nG0[]))), Int(nG0[])))
    nG0 = glam_release!(nG0, glam_args)
    _ok_13757 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _condition_13758 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
    (_condition_13758, D, D_new, G, ) = kernel_70e9676b32d94e2fbf6f0bda61071c1e(D, source, G, D_new, _ok_13757, _condition_13758, finch_size(G, 0), finch_size(G, 1))
    _ok_13757 = glam_release!(_ok_13757, glam_args)
    if _condition_13758[]
        _condition_13758 = glam_release!(_condition_13758, glam_args)
        _delta_13729 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _start_13730 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_delta_13729, _start_13730, D, G, ) = kernel_a4942a2cf9d741dc9155da883ce307e9(D, G, _delta_13729, _start_13730, finch_size(D, 0))
        D_new = glam_release!(D_new, glam_args)
        _init_arg_13732 = glam_size(D, 0)
        _D_bucket_13731 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13732[]))), Int(_init_arg_13732[])))
        _ok_13739 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _condition_13756 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_bucket_13731, _condition_13756, _delta_13729, _init_arg_13732, _start_13730, D, G, ) = kernel_4afc346afdc64e37b5d03669876ae631(G, _delta_13729, _D_bucket_13731, _init_arg_13732, _start_13730, D, _ok_13739, _condition_13756, finch_size(G, 0), finch_size(G, 1))
        _ok_13739 = glam_release!(_ok_13739, glam_args)
        if _condition_13756[]
            _condition_13756 = glam_release!(_condition_13756, glam_args)
            _D_reached_13744 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13732[]))), Int(_init_arg_13732[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13732[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13732 = glam_release!(_init_arg_13732, glam_args)
            _bucket_13740 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13741 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13746 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13731, _D_reached_13744, _bucket_13740, _condition_13746, _delta_13729, _start_13730, D, G, ) = kernel_0b971b33a8554261a524456479073dd3(_D_bucket_13731, _D_reached_13744, _delta_13729, _start_13730, D, G, _bucket_13740, _remaining_13741, _condition_13746)
            _remaining_13741 = glam_release!(_remaining_13741, glam_args)
            _init_arg_13769 = glam_size(_D_bucket_13731, 0)
            _D_bucket_13731 = glam_release!(_D_bucket_13731, glam_args)
            _active_13760 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13769[]))), Int(_init_arg_13769[])))
            _init_arg_13769 = glam_release!(_init_arg_13769, glam_args)
            __active_13760_nnz_count_13785 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13760_nnz_count_13785 = glam_release!(__active_13760_nnz_count_13785, glam_args)
            _init_arg_13771 = glam_size(_D_reached_13744, 0)
            _D_reached_13744 = glam_release!(_D_reached_13744, glam_args)
            __D_reached_13744_new_13767 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13771[]))), Int(_init_arg_13771[])))
            _init_arg_13771 = glam_release!(_init_arg_13771, glam_args)
            ___D_reached_13744_new_13767_nnz_count_13797 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13783 = glam_size(_active_13760, 0)
            _active_13760 = glam_release!(_active_13760, glam_args)
            __active_13760_alt_13782 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13783[]))), Int(_init_arg_13783[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13783[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13783 = glam_release!(_init_arg_13783, glam_args)
            _init_arg_13795 = glam_size(__D_reached_13744_new_13767, 0)
            ___D_reached_13744_new_13767_alt_13794 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13795[]))), Int(_init_arg_13795[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13795[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13795 = glam_release!(_init_arg_13795, glam_args)
            _G_stored_13802 = glam_dimension_size(G, 1)
            _G_stored_13811 = glam_dimension_size(G, 1)
            while _condition_13746[]
                _condition_13746 = glam_release!(_condition_13746, glam_args)
                _lo_13742 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13743 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13760 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13731_prev_13759 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13760_in_dense_13784 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13744_new_13767_in_dense_13796 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13760_nnz_count_13785 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_dense_13784, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _changed_13768, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_nnz_count_13785, ) = kernel_f749a4a6556745b28fbf8eb9d6b0b43b(_start_13730, _bucket_13740, _delta_13729, D, ___D_reached_13744_new_13767_alt_13794, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, G, _lo_13742, _hi_13743, _active_13760, __D_bucket_13731_prev_13759, _changed_13768, __active_13760_in_dense_13784, ___D_reached_13744_new_13767_in_dense_13796, __active_13760_nnz_count_13785, finch_size(D, 0))
                while _changed_13768[]
                    _changed_13768 = glam_release!(_changed_13768, glam_args)
                    ___D_reached_13744_new_13767_in_dense_13796 = glam_release!(___D_reached_13744_new_13767_in_dense_13796, glam_args)
                    if __active_13760_in_dense_13784[]
                        __active_13760_in_dense_13784 = glam_release!(__active_13760_in_dense_13784, glam_args)
                        ___D_reached_13744_new_13767_size_13799 = glam_size(__D_reached_13744_new_13767, 0)
                        __active_13760_stored_13800 = glam_nnz(_active_13760, __active_13760_nnz_count_13785, 0)
                        _G_size_13801 = glam_size(G, 0)
                        ___D_reached_13744_new_13767_est_13803 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13744_new_13767_use_dense_13798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_78963719a97e4c0b8d6b3dca5da54820(__active_13760_stored_13800, _G_size_13801, _G_stored_13802, ___D_reached_13744_new_13767_size_13799, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_est_13803, ___D_reached_13744_new_13767_use_dense_13798)
                        ___D_reached_13744_new_13767_est_13803 = glam_release!(___D_reached_13744_new_13767_est_13803, glam_args)
                        ___D_reached_13744_new_13767_size_13799 = glam_release!(___D_reached_13744_new_13767_size_13799, glam_args)
                        __active_13760_stored_13800 = glam_release!(__active_13760_stored_13800, glam_args)
                        _G_size_13801 = glam_release!(_G_size_13801, glam_args)
                        if ___D_reached_13744_new_13767_use_dense_13798[]
                            ___D_reached_13744_new_13767_nnz_count_13797 = glam_release!(___D_reached_13744_new_13767_nnz_count_13797, glam_args)
                            __D_reached_13744_new_13767 = glam_release!(__D_reached_13744_new_13767, glam_args)
                            __D_reached_13744_new_13767 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13744_new_13767_nnz_count_13797 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_nnz_count_13797, ) = kernel_e3766227545d43cfbe4a65d3090d8677(_active_13760, G, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, __D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, finch_size(_active_13760, 0), finch_size(G, 1))
                            ___D_reached_13744_new_13767_use_dense_13798 = glam_release!(___D_reached_13744_new_13767_use_dense_13798, glam_args)
                            ___D_reached_13744_new_13767_stored_13804 = glam_nnz(__D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, 0)
                            ___D_reached_13744_new_13767_size_13805 = glam_size(__D_reached_13744_new_13767, 0)
                            ___D_reached_13744_new_13767_use_dense_13798 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13744_new_13767_to_sparse_13806 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_to_sparse_13806, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_38f84a0166244ceab80588b3ba59dfe1(___D_reached_13744_new_13767_stored_13804, ___D_reached_13744_new_13767_size_13805, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_use_dense_13798, ___D_reached_13744_new_13767_to_sparse_13806)
                            ___D_reached_13744_new_13767_size_13805 = glam_release!(___D_reached_13744_new_13767_size_13805, glam_args)
                            ___D_reached_13744_new_13767_stored_13804 = glam_release!(___D_reached_13744_new_13767_stored_13804, glam_args)
                            if ___D_reached_13744_new_13767_to_sparse_13806[]
                                ___D_reached_13744_new_13767_to_sparse_13806 = glam_release!(___D_reached_13744_new_13767_to_sparse_13806, glam_args)
                                ___D_reached_13744_new_13767_alt_13794 = glam_release!(___D_reached_13744_new_13767_alt_13794, glam_args)
                                ___D_reached_13744_new_13767_alt_13794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13744_new_13767, 0), ))
                                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_d3334b6026864ca0978e2775a9cd7231(__D_reached_13744_new_13767, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_alt_13794, finch_size(__D_reached_13744_new_13767, 0))
                            else
                                ___D_reached_13744_new_13767_to_sparse_13806 = glam_release!(___D_reached_13744_new_13767_to_sparse_13806, glam_args)
                            end
                        else
                            ___D_reached_13744_new_13767_alt_13794 = glam_release!(___D_reached_13744_new_13767_alt_13794, glam_args)
                            ___D_reached_13744_new_13767_alt_13794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_1ceb99cb3baf406f8f2a7911bd3cdd8a(_active_13760, G, ___D_reached_13744_new_13767_use_dense_13798, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, ___D_reached_13744_new_13767_alt_13794, finch_size(_active_13760, 0), finch_size(G, 1))
                        end
                        ___D_reached_13744_new_13767_in_dense_13796 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_08cbcca5ee70494ca8fac852da244e32(___D_reached_13744_new_13767_use_dense_13798, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_in_dense_13796)
                        ___D_reached_13744_new_13767_use_dense_13798 = glam_release!(___D_reached_13744_new_13767_use_dense_13798, glam_args)
                    else
                        __active_13760_in_dense_13784 = glam_release!(__active_13760_in_dense_13784, glam_args)
                        ___D_reached_13744_new_13767_size_13808 = glam_size(__D_reached_13744_new_13767, 0)
                        ___active_13760_alt_13782_stored_13809 = glam_dimension_size(__active_13760_alt_13782, 0)
                        _G_size_13810 = glam_size(G, 0)
                        ___D_reached_13744_new_13767_est_13812 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13744_new_13767_use_dense_13807 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_0b29f3c4c66a46cda3dd0fb6a42b758c(___active_13760_alt_13782_stored_13809, _G_size_13810, _G_stored_13811, ___D_reached_13744_new_13767_size_13808, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_est_13812, ___D_reached_13744_new_13767_use_dense_13807)
                        ___D_reached_13744_new_13767_est_13812 = glam_release!(___D_reached_13744_new_13767_est_13812, glam_args)
                        ___D_reached_13744_new_13767_size_13808 = glam_release!(___D_reached_13744_new_13767_size_13808, glam_args)
                        ___active_13760_alt_13782_stored_13809 = glam_release!(___active_13760_alt_13782_stored_13809, glam_args)
                        _G_size_13810 = glam_release!(_G_size_13810, glam_args)
                        if ___D_reached_13744_new_13767_use_dense_13807[]
                            ___D_reached_13744_new_13767_nnz_count_13797 = glam_release!(___D_reached_13744_new_13767_nnz_count_13797, glam_args)
                            __D_reached_13744_new_13767 = glam_release!(__D_reached_13744_new_13767, glam_args)
                            __D_reached_13744_new_13767 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                            ___D_reached_13744_new_13767_nnz_count_13797 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_nnz_count_13797, ) = kernel_6a7001fde62d412daf1f307a3cf5af12(__active_13760_alt_13782, G, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, __D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, finch_size(__active_13760_alt_13782, 0), finch_size(G, 1))
                            ___D_reached_13744_new_13767_use_dense_13807 = glam_release!(___D_reached_13744_new_13767_use_dense_13807, glam_args)
                            ___D_reached_13744_new_13767_stored_13813 = glam_nnz(__D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, 0)
                            ___D_reached_13744_new_13767_size_13814 = glam_size(__D_reached_13744_new_13767, 0)
                            ___D_reached_13744_new_13767_use_dense_13807 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13744_new_13767_to_sparse_13815 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_to_sparse_13815, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_38f84a0166244ceab80588b3ba59dfe1(___D_reached_13744_new_13767_stored_13813, ___D_reached_13744_new_13767_size_13814, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_use_dense_13807, ___D_reached_13744_new_13767_to_sparse_13815)
                            ___D_reached_13744_new_13767_size_13814 = glam_release!(___D_reached_13744_new_13767_size_13814, glam_args)
                            ___D_reached_13744_new_13767_stored_13813 = glam_release!(___D_reached_13744_new_13767_stored_13813, glam_args)
                            if ___D_reached_13744_new_13767_to_sparse_13815[]
                                ___D_reached_13744_new_13767_to_sparse_13815 = glam_release!(___D_reached_13744_new_13767_to_sparse_13815, glam_args)
                                ___D_reached_13744_new_13767_alt_13794 = glam_release!(___D_reached_13744_new_13767_alt_13794, glam_args)
                                ___D_reached_13744_new_13767_alt_13794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13744_new_13767, 0), ))
                                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_d3334b6026864ca0978e2775a9cd7231(__D_reached_13744_new_13767, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_alt_13794, finch_size(__D_reached_13744_new_13767, 0))
                            else
                                ___D_reached_13744_new_13767_to_sparse_13815 = glam_release!(___D_reached_13744_new_13767_to_sparse_13815, glam_args)
                            end
                        else
                            ___D_reached_13744_new_13767_alt_13794 = glam_release!(___D_reached_13744_new_13767_alt_13794, glam_args)
                            ___D_reached_13744_new_13767_alt_13794 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_4ea729f78ceb4fe6819fb7be5b9563ba(__active_13760_alt_13782, G, ___D_reached_13744_new_13767_use_dense_13807, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, ___D_reached_13744_new_13767_alt_13794, finch_size(__active_13760_alt_13782, 0), finch_size(G, 1))
                        end
                        ___D_reached_13744_new_13767_in_dense_13796 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_08cbcca5ee70494ca8fac852da244e32(___D_reached_13744_new_13767_use_dense_13807, ___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ___D_reached_13744_new_13767_in_dense_13796)
                        ___D_reached_13744_new_13767_use_dense_13807 = glam_release!(___D_reached_13744_new_13767_use_dense_13807, glam_args)
                    end
                    if ___D_reached_13744_new_13767_in_dense_13796[]
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_2f2dc075ceaa48729075a80a22ae7c97(D, __D_reached_13744_new_13767, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, G, finch_size(D, 0))
                        __active_13760_size_13787 = glam_size(_active_13760, 0)
                        ___D_reached_13744_new_13767_stored_13788 = glam_nnz(__D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, 0)
                        __active_13760_est_13789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13760_use_dense_13786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_ea64bf0f150d4543bbc21ab831f4d63e(___D_reached_13744_new_13767_stored_13788, __active_13760_size_13787, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_est_13789, __active_13760_use_dense_13786)
                        ___D_reached_13744_new_13767_stored_13788 = glam_release!(___D_reached_13744_new_13767_stored_13788, glam_args)
                        __active_13760_est_13789 = glam_release!(__active_13760_est_13789, glam_args)
                        __active_13760_size_13787 = glam_release!(__active_13760_size_13787, glam_args)
                        if __active_13760_use_dense_13786[]
                            __active_13760_nnz_count_13785 = glam_release!(__active_13760_nnz_count_13785, glam_args)
                            _active_13760 = glam_release!(_active_13760, glam_args)
                            _active_13760 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13744_new_13767, 0), ))
                            __active_13760_nnz_count_13785 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_nnz_count_13785, ) = kernel_6af88f38a3ce412987aea924c5c17f2e(__D_reached_13744_new_13767, __D_bucket_13731_prev_13759, D, _lo_13742, _hi_13743, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, G, _active_13760, __active_13760_nnz_count_13785, finch_size(__D_reached_13744_new_13767, 0))
                            __active_13760_use_dense_13786 = glam_release!(__active_13760_use_dense_13786, glam_args)
                            __active_13760_stored_13790 = glam_nnz(_active_13760, __active_13760_nnz_count_13785, 0)
                            __active_13760_size_13791 = glam_size(_active_13760, 0)
                            __active_13760_use_dense_13786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13760_to_sparse_13792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_to_sparse_13792, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_9de06439c0214080a8577dc3af2fbcc4(__active_13760_stored_13790, __active_13760_size_13791, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_use_dense_13786, __active_13760_to_sparse_13792)
                            __active_13760_size_13791 = glam_release!(__active_13760_size_13791, glam_args)
                            __active_13760_stored_13790 = glam_release!(__active_13760_stored_13790, glam_args)
                            if __active_13760_to_sparse_13792[]
                                __active_13760_to_sparse_13792 = glam_release!(__active_13760_to_sparse_13792, glam_args)
                                __active_13760_alt_13782 = glam_release!(__active_13760_alt_13782, glam_args)
                                __active_13760_alt_13782 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13760, 0), ))
                                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_0398727a510b4564b0f81cf65007fad5(_active_13760, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_alt_13782, finch_size(_active_13760, 0))
                            else
                                __active_13760_to_sparse_13792 = glam_release!(__active_13760_to_sparse_13792, glam_args)
                            end
                        else
                            __active_13760_alt_13782 = glam_release!(__active_13760_alt_13782, glam_args)
                            __active_13760_alt_13782 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13744_new_13767, 0), ))
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_fa4bf25f89a34b3d94f40e1774bb8902(__D_reached_13744_new_13767, __D_bucket_13731_prev_13759, D, _lo_13742, _hi_13743, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _start_13730, G, __active_13760_alt_13782, finch_size(__D_reached_13744_new_13767, 0))
                        end
                    else
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_255cc060adb14609924429bb15e37c3c(D, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, G, finch_size(D, 0))
                        __active_13760_size_13787 = glam_size(_active_13760, 0)
                        ___D_reached_13744_new_13767_stored_13788 = glam_dimension_size(___D_reached_13744_new_13767_alt_13794, 0)
                        __active_13760_est_13789 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13760_use_dense_13786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_ea64bf0f150d4543bbc21ab831f4d63e(___D_reached_13744_new_13767_stored_13788, __active_13760_size_13787, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_est_13789, __active_13760_use_dense_13786)
                        ___D_reached_13744_new_13767_stored_13788 = glam_release!(___D_reached_13744_new_13767_stored_13788, glam_args)
                        __active_13760_est_13789 = glam_release!(__active_13760_est_13789, glam_args)
                        __active_13760_size_13787 = glam_release!(__active_13760_size_13787, glam_args)
                        if __active_13760_use_dense_13786[]
                            __active_13760_nnz_count_13785 = glam_release!(__active_13760_nnz_count_13785, glam_args)
                            _active_13760 = glam_release!(_active_13760, glam_args)
                            _active_13760 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13744_new_13767_alt_13794, 0), ))
                            __active_13760_nnz_count_13785 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_nnz_count_13785, ) = kernel_f00cce1072714270bd1632be5a684681(___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, D, _lo_13742, _hi_13743, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, G, _active_13760, __active_13760_nnz_count_13785, finch_size(___D_reached_13744_new_13767_alt_13794, 0))
                            __active_13760_use_dense_13786 = glam_release!(__active_13760_use_dense_13786, glam_args)
                            __active_13760_stored_13790 = glam_nnz(_active_13760, __active_13760_nnz_count_13785, 0)
                            __active_13760_size_13791 = glam_size(_active_13760, 0)
                            __active_13760_use_dense_13786 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13760_to_sparse_13792 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_to_sparse_13792, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_9de06439c0214080a8577dc3af2fbcc4(__active_13760_stored_13790, __active_13760_size_13791, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_use_dense_13786, __active_13760_to_sparse_13792)
                            __active_13760_size_13791 = glam_release!(__active_13760_size_13791, glam_args)
                            __active_13760_stored_13790 = glam_release!(__active_13760_stored_13790, glam_args)
                            if __active_13760_to_sparse_13792[]
                                __active_13760_to_sparse_13792 = glam_release!(__active_13760_to_sparse_13792, glam_args)
                                __active_13760_alt_13782 = glam_release!(__active_13760_alt_13782, glam_args)
                                __active_13760_alt_13782 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13760, 0), ))
                                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_0398727a510b4564b0f81cf65007fad5(_active_13760, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_alt_13782, finch_size(_active_13760, 0))
                            else
                                __active_13760_to_sparse_13792 = glam_release!(__active_13760_to_sparse_13792, glam_args)
                            end
                        else
                            __active_13760_alt_13782 = glam_release!(__active_13760_alt_13782, glam_args)
                            __active_13760_alt_13782 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13744_new_13767_alt_13794, 0), ))
                            (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_df2c3a3c5bed4e7eafdedc331cc7567d(___D_reached_13744_new_13767_alt_13794, __D_bucket_13731_prev_13759, D, _lo_13742, _hi_13743, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _start_13730, G, __active_13760_alt_13782, finch_size(___D_reached_13744_new_13767_alt_13794, 0))
                        end
                    end
                    __active_13760_in_dense_13784 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_dense_13784, __active_13760_use_dense_13786, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_1e8131f8e4374fd3a5d52680636ca6c8(__active_13760_use_dense_13786, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, __active_13760_in_dense_13784)
                    if __active_13760_use_dense_13786[]
                        __active_13760_use_dense_13786 = glam_release!(__active_13760_use_dense_13786, glam_args)
                        _changed_13768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_dense_13784, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _changed_13768, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_a21ba9cd13f24f6b9ad7740720b1d46e(_active_13760, D, _lo_13742, _hi_13743, __D_bucket_13731_prev_13759, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_dense_13784, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, G, _changed_13768, finch_size(_active_13760, 0))
                    else
                        __active_13760_use_dense_13786 = glam_release!(__active_13760_use_dense_13786, glam_args)
                        _changed_13768 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_bucket_13731_prev_13759, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_dense_13784, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _changed_13768, _delta_13729, _hi_13743, _lo_13742, _start_13730, D, G, ) = kernel_35e640fba6954c329b9614a2dc4259a5(__active_13760_alt_13782, D, _lo_13742, _hi_13743, __D_bucket_13731_prev_13759, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_in_dense_13784, _G_stored_13802, _G_stored_13811, _active_13760, _bucket_13740, _delta_13729, _start_13730, G, _changed_13768, finch_size(__active_13760_alt_13782, 0))
                    end
                end
                _changed_13768 = glam_release!(_changed_13768, glam_args)
                __active_13760_in_alt_13793 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_alt_13782, __active_13760_in_alt_13793, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, ) = kernel_0849c84166ef46ab9fcb909ae9aa4568(__active_13760_in_dense_13784, ___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_dense_13796, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, __active_13760_in_alt_13793)
                __D_bucket_13731_prev_13759 = glam_release!(__D_bucket_13731_prev_13759, glam_args)
                __active_13760_in_dense_13784 = glam_release!(__active_13760_in_dense_13784, glam_args)
                __active_13760_nnz_count_13785 = glam_release!(__active_13760_nnz_count_13785, glam_args)
                _active_13760 = glam_release!(_active_13760, glam_args)
                _hi_13743 = glam_release!(_hi_13743, glam_args)
                _lo_13742 = glam_release!(_lo_13742, glam_args)
                if __active_13760_in_alt_13793[]
                    __active_13760_in_alt_13793 = glam_release!(__active_13760_in_alt_13793, glam_args)
                else
                    __active_13760_in_alt_13793 = glam_release!(__active_13760_in_alt_13793, glam_args)
                end
                ___D_reached_13744_new_13767_in_alt_13816 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13744_new_13767_alt_13794, ___D_reached_13744_new_13767_in_alt_13816, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, ) = kernel_7512e8464c6b4255b112d9f4124151da(___D_reached_13744_new_13767_in_dense_13796, ___D_reached_13744_new_13767_alt_13794, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, ___D_reached_13744_new_13767_in_alt_13816)
                ___D_reached_13744_new_13767_in_dense_13796 = glam_release!(___D_reached_13744_new_13767_in_dense_13796, glam_args)
                if ___D_reached_13744_new_13767_in_alt_13816[]
                    ___D_reached_13744_new_13767_in_alt_13816 = glam_release!(___D_reached_13744_new_13767_in_alt_13816, glam_args)
                    ___D_reached_13744_new_13767_nnz_count_13797 = glam_release!(___D_reached_13744_new_13767_nnz_count_13797, glam_args)
                    __D_reached_13744_new_13767 = glam_release!(__D_reached_13744_new_13767, glam_args)
                    __D_reached_13744_new_13767 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13744_new_13767_alt_13794, 0), ))
                    ___D_reached_13744_new_13767_nnz_count_13797 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13744_new_13767_alt_13794, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, ___D_reached_13744_new_13767_nnz_count_13797, ) = kernel_914481dbec6d4c558e136e08e39c1713(___D_reached_13744_new_13767_alt_13794, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _delta_13729, _start_13730, D, G, __D_reached_13744_new_13767, ___D_reached_13744_new_13767_nnz_count_13797, finch_size(___D_reached_13744_new_13767_alt_13794, 0))
                else
                    ___D_reached_13744_new_13767_in_alt_13816 = glam_release!(___D_reached_13744_new_13767_in_alt_13816, glam_args)
                end
                _remaining_13741 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13746 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13744_new_13767_alt_13794, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, _bucket_13740, _condition_13746, _delta_13729, _start_13730, D, G, ) = kernel_4c8398f09fdc4a818b39e866322ad407(_bucket_13740, D, _start_13730, _delta_13729, ___D_reached_13744_new_13767_alt_13794, __D_reached_13744_new_13767, __active_13760_alt_13782, _G_stored_13802, _G_stored_13811, G, _remaining_13741, _condition_13746, finch_size(D, 0))
                _remaining_13741 = glam_release!(_remaining_13741, glam_args)
            end
            _condition_13746 = glam_release!(_condition_13746, glam_args)
            ___D_reached_13744_new_13767_alt_13794 = glam_release!(___D_reached_13744_new_13767_alt_13794, glam_args)
            ___D_reached_13744_new_13767_nnz_count_13797 = glam_release!(___D_reached_13744_new_13767_nnz_count_13797, glam_args)
            __D_reached_13744_new_13767 = glam_release!(__D_reached_13744_new_13767, glam_args)
            __active_13760_alt_13782 = glam_release!(__active_13760_alt_13782, glam_args)
            _G_stored_13802 = glam_release!(_G_stored_13802, glam_args)
            _G_stored_13811 = glam_release!(_G_stored_13811, glam_args)
            _bucket_13740 = glam_release!(_bucket_13740, glam_args)
            _delta_13729 = glam_release!(_delta_13729, glam_args)
            _start_13730 = glam_release!(_start_13730, glam_args)
        else
            _condition_13756 = glam_release!(_condition_13756, glam_args)
            _G_L_13733 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_13736 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            (_D_bucket_13731, _G_H_13736, _G_L_13733, _delta_13729, _init_arg_13732, _start_13730, D, ) = kernel_f58236aea5c04d4e996b6c4d01762c7d(_delta_13729, G, _D_bucket_13731, _init_arg_13732, _start_13730, D, _G_L_13733, _G_H_13736, finch_size(G, 0), finch_size(G, 1))
            _D_reached_13751 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13732[]))), Int(_init_arg_13732[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13732[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13732 = glam_release!(_init_arg_13732, glam_args)
            _bucket_13747 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _remaining_13748 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
            _condition_13755 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (_D_bucket_13731, _D_reached_13751, _G_H_13736, _G_L_13733, _bucket_13747, _condition_13755, _delta_13729, _start_13730, D, ) = kernel_5b1c20b58acd4388a15a1b7632d74b8b(_D_bucket_13731, _D_reached_13751, _G_H_13736, _G_L_13733, _delta_13729, _start_13730, D, _bucket_13747, _remaining_13748, _condition_13755)
            _remaining_13748 = glam_release!(_remaining_13748, glam_args)
            _init_arg_13774 = glam_size(_D_bucket_13731, 0)
            _D_bucket_13731 = glam_release!(_D_bucket_13731, glam_args)
            _active_13762 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13774[]))), Int(_init_arg_13774[])))
            _init_arg_13774 = glam_release!(_init_arg_13774, glam_args)
            __active_13762_nnz_count_13820 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_13762_nnz_count_13820 = glam_release!(__active_13762_nnz_count_13820, glam_args)
            _init_arg_13776 = glam_size(_D_reached_13751, 0)
            _D_reached_13751 = glam_release!(_D_reached_13751, glam_args)
            __D_reached_13751_new_13772 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13776[]))), Int(_init_arg_13776[])))
            _init_arg_13776 = glam_release!(_init_arg_13776, glam_args)
            ___D_reached_13751_new_13772_nnz_count_13832 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_13818 = glam_size(_active_13762, 0)
            _active_13762 = glam_release!(_active_13762, glam_args)
            __active_13762_alt_13817 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13818[]))), Int(_init_arg_13818[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13818[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13818 = glam_release!(_init_arg_13818, glam_args)
            _init_arg_13830 = glam_size(__D_reached_13751_new_13772, 0)
            ___D_reached_13751_new_13772_alt_13829 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13830[]))), Int(_init_arg_13830[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13830[])), Finch.PlusOneVector(Int64[])))
            _init_arg_13830 = glam_release!(_init_arg_13830, glam_args)
            __G_L_13733_stored_13837 = glam_dimension_size(_G_L_13733, 1)
            __G_L_13733_stored_13846 = glam_dimension_size(_G_L_13733, 1)
            while _condition_13755[]
                _condition_13755 = glam_release!(_condition_13755, glam_args)
                _lo_13749 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _hi_13750 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                _active_13762 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                __D_bucket_13731_prev_13761 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _changed_13773 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13762_in_dense_13819 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                ___D_reached_13751_new_13772_in_dense_13831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                __active_13762_nnz_count_13820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_dense_13819, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _changed_13773, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_nnz_count_13820, ) = kernel_e3ef4398b9d94875b684375e0a2f5edd(_start_13730, _bucket_13747, _delta_13729, D, ___D_reached_13751_new_13772_alt_13829, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _lo_13749, _hi_13750, _active_13762, __D_bucket_13731_prev_13761, _changed_13773, __active_13762_in_dense_13819, ___D_reached_13751_new_13772_in_dense_13831, __active_13762_nnz_count_13820, finch_size(D, 0))
                while _changed_13773[]
                    _changed_13773 = glam_release!(_changed_13773, glam_args)
                    ___D_reached_13751_new_13772_in_dense_13831 = glam_release!(___D_reached_13751_new_13772_in_dense_13831, glam_args)
                    if __active_13762_in_dense_13819[]
                        __active_13762_in_dense_13819 = glam_release!(__active_13762_in_dense_13819, glam_args)
                        ___D_reached_13751_new_13772_size_13834 = glam_size(__D_reached_13751_new_13772, 0)
                        __active_13762_stored_13835 = glam_nnz(_active_13762, __active_13762_nnz_count_13820, 0)
                        __G_L_13733_size_13836 = glam_size(_G_L_13733, 0)
                        ___D_reached_13751_new_13772_est_13838 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13751_new_13772_use_dense_13833 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_c0ed22cba4b347c88a9eed489b7bfdc4(__active_13762_stored_13835, __G_L_13733_size_13836, __G_L_13733_stored_13837, ___D_reached_13751_new_13772_size_13834, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_est_13838, ___D_reached_13751_new_13772_use_dense_13833)
                        ___D_reached_13751_new_13772_est_13838 = glam_release!(___D_reached_13751_new_13772_est_13838, glam_args)
                        ___D_reached_13751_new_13772_size_13834 = glam_release!(___D_reached_13751_new_13772_size_13834, glam_args)
                        __G_L_13733_size_13836 = glam_release!(__G_L_13733_size_13836, glam_args)
                        __active_13762_stored_13835 = glam_release!(__active_13762_stored_13835, glam_args)
                        if ___D_reached_13751_new_13772_use_dense_13833[]
                            ___D_reached_13751_new_13772_nnz_count_13832 = glam_release!(___D_reached_13751_new_13772_nnz_count_13832, glam_args)
                            __D_reached_13751_new_13772 = glam_release!(__D_reached_13751_new_13772, glam_args)
                            __D_reached_13751_new_13772 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13733, 1), ))
                            ___D_reached_13751_new_13772_nnz_count_13832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_nnz_count_13832, ) = kernel_747545828fa7408d8373df1a6d5be999(_active_13762, _G_L_13733, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, finch_size(_active_13762, 0), finch_size(_G_L_13733, 1))
                            ___D_reached_13751_new_13772_use_dense_13833 = glam_release!(___D_reached_13751_new_13772_use_dense_13833, glam_args)
                            ___D_reached_13751_new_13772_stored_13839 = glam_nnz(__D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, 0)
                            ___D_reached_13751_new_13772_size_13840 = glam_size(__D_reached_13751_new_13772, 0)
                            ___D_reached_13751_new_13772_use_dense_13833 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13751_new_13772_to_sparse_13841 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_to_sparse_13841, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_532ac32670454025995a153b125e9a38(___D_reached_13751_new_13772_stored_13839, ___D_reached_13751_new_13772_size_13840, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_use_dense_13833, ___D_reached_13751_new_13772_to_sparse_13841)
                            ___D_reached_13751_new_13772_size_13840 = glam_release!(___D_reached_13751_new_13772_size_13840, glam_args)
                            ___D_reached_13751_new_13772_stored_13839 = glam_release!(___D_reached_13751_new_13772_stored_13839, glam_args)
                            if ___D_reached_13751_new_13772_to_sparse_13841[]
                                ___D_reached_13751_new_13772_to_sparse_13841 = glam_release!(___D_reached_13751_new_13772_to_sparse_13841, glam_args)
                                ___D_reached_13751_new_13772_alt_13829 = glam_release!(___D_reached_13751_new_13772_alt_13829, glam_args)
                                ___D_reached_13751_new_13772_alt_13829 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13751_new_13772, 0), ))
                                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_4dfd47a90390469bbef822d78d171648(__D_reached_13751_new_13772, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_alt_13829, finch_size(__D_reached_13751_new_13772, 0))
                            else
                                ___D_reached_13751_new_13772_to_sparse_13841 = glam_release!(___D_reached_13751_new_13772_to_sparse_13841, glam_args)
                            end
                        else
                            ___D_reached_13751_new_13772_alt_13829 = glam_release!(___D_reached_13751_new_13772_alt_13829, glam_args)
                            ___D_reached_13751_new_13772_alt_13829 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13733, 1), ))
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_305ac7c362814573b89a670ef41e2ef1(_active_13762, _G_L_13733, ___D_reached_13751_new_13772_use_dense_13833, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_alt_13829, finch_size(_active_13762, 0), finch_size(_G_L_13733, 1))
                        end
                        ___D_reached_13751_new_13772_in_dense_13831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_bec2d1fa993342dcacd11b6e8b29b47d(___D_reached_13751_new_13772_use_dense_13833, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_in_dense_13831)
                        ___D_reached_13751_new_13772_use_dense_13833 = glam_release!(___D_reached_13751_new_13772_use_dense_13833, glam_args)
                    else
                        __active_13762_in_dense_13819 = glam_release!(__active_13762_in_dense_13819, glam_args)
                        ___D_reached_13751_new_13772_size_13843 = glam_size(__D_reached_13751_new_13772, 0)
                        ___active_13762_alt_13817_stored_13844 = glam_dimension_size(__active_13762_alt_13817, 0)
                        __G_L_13733_size_13845 = glam_size(_G_L_13733, 0)
                        ___D_reached_13751_new_13772_est_13847 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        ___D_reached_13751_new_13772_use_dense_13842 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_fad80efeae5f4110a150a7fdd3d7a2d3(___active_13762_alt_13817_stored_13844, __G_L_13733_size_13845, __G_L_13733_stored_13846, ___D_reached_13751_new_13772_size_13843, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_est_13847, ___D_reached_13751_new_13772_use_dense_13842)
                        ___D_reached_13751_new_13772_est_13847 = glam_release!(___D_reached_13751_new_13772_est_13847, glam_args)
                        ___D_reached_13751_new_13772_size_13843 = glam_release!(___D_reached_13751_new_13772_size_13843, glam_args)
                        ___active_13762_alt_13817_stored_13844 = glam_release!(___active_13762_alt_13817_stored_13844, glam_args)
                        __G_L_13733_size_13845 = glam_release!(__G_L_13733_size_13845, glam_args)
                        if ___D_reached_13751_new_13772_use_dense_13842[]
                            ___D_reached_13751_new_13772_nnz_count_13832 = glam_release!(___D_reached_13751_new_13772_nnz_count_13832, glam_args)
                            __D_reached_13751_new_13772 = glam_release!(__D_reached_13751_new_13772, glam_args)
                            __D_reached_13751_new_13772 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_G_L_13733, 1), ))
                            ___D_reached_13751_new_13772_nnz_count_13832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_nnz_count_13832, ) = kernel_45089b92e8664f65a3a5d6c18723e9d0(__active_13762_alt_13817, _G_L_13733, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __G_L_13733_stored_13837, __G_L_13733_stored_13846, _G_H_13736, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, finch_size(__active_13762_alt_13817, 0), finch_size(_G_L_13733, 1))
                            ___D_reached_13751_new_13772_use_dense_13842 = glam_release!(___D_reached_13751_new_13772_use_dense_13842, glam_args)
                            ___D_reached_13751_new_13772_stored_13848 = glam_nnz(__D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, 0)
                            ___D_reached_13751_new_13772_size_13849 = glam_size(__D_reached_13751_new_13772, 0)
                            ___D_reached_13751_new_13772_use_dense_13842 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            ___D_reached_13751_new_13772_to_sparse_13850 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_to_sparse_13850, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_532ac32670454025995a153b125e9a38(___D_reached_13751_new_13772_stored_13848, ___D_reached_13751_new_13772_size_13849, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_use_dense_13842, ___D_reached_13751_new_13772_to_sparse_13850)
                            ___D_reached_13751_new_13772_size_13849 = glam_release!(___D_reached_13751_new_13772_size_13849, glam_args)
                            ___D_reached_13751_new_13772_stored_13848 = glam_release!(___D_reached_13751_new_13772_stored_13848, glam_args)
                            if ___D_reached_13751_new_13772_to_sparse_13850[]
                                ___D_reached_13751_new_13772_to_sparse_13850 = glam_release!(___D_reached_13751_new_13772_to_sparse_13850, glam_args)
                                ___D_reached_13751_new_13772_alt_13829 = glam_release!(___D_reached_13751_new_13772_alt_13829, glam_args)
                                ___D_reached_13751_new_13772_alt_13829 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13751_new_13772, 0), ))
                                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_4dfd47a90390469bbef822d78d171648(__D_reached_13751_new_13772, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_alt_13829, finch_size(__D_reached_13751_new_13772, 0))
                            else
                                ___D_reached_13751_new_13772_to_sparse_13850 = glam_release!(___D_reached_13751_new_13772_to_sparse_13850, glam_args)
                            end
                        else
                            ___D_reached_13751_new_13772_alt_13829 = glam_release!(___D_reached_13751_new_13772_alt_13829, glam_args)
                            ___D_reached_13751_new_13772_alt_13829 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_G_L_13733, 1), ))
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_9a0851e082d6437dbafc8a67495a2de1(__active_13762_alt_13817, _G_L_13733, ___D_reached_13751_new_13772_use_dense_13842, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, _G_H_13736, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_alt_13829, finch_size(__active_13762_alt_13817, 0), finch_size(_G_L_13733, 1))
                        end
                        ___D_reached_13751_new_13772_in_dense_13831 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_bec2d1fa993342dcacd11b6e8b29b47d(___D_reached_13751_new_13772_use_dense_13842, ___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_in_dense_13831)
                        ___D_reached_13751_new_13772_use_dense_13842 = glam_release!(___D_reached_13751_new_13772_use_dense_13842, glam_args)
                    end
                    if ___D_reached_13751_new_13772_in_dense_13831[]
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_90a2a44f038f441cb9ebcbf2b4750a6a(D, __D_reached_13751_new_13772, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, finch_size(D, 0))
                        __active_13762_size_13822 = glam_size(_active_13762, 0)
                        ___D_reached_13751_new_13772_stored_13823 = glam_nnz(__D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, 0)
                        __active_13762_est_13824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13762_use_dense_13821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_5fc87b39eacc49edaaea82ee954bc2d1(___D_reached_13751_new_13772_stored_13823, __active_13762_size_13822, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_est_13824, __active_13762_use_dense_13821)
                        ___D_reached_13751_new_13772_stored_13823 = glam_release!(___D_reached_13751_new_13772_stored_13823, glam_args)
                        __active_13762_est_13824 = glam_release!(__active_13762_est_13824, glam_args)
                        __active_13762_size_13822 = glam_release!(__active_13762_size_13822, glam_args)
                        if __active_13762_use_dense_13821[]
                            __active_13762_nnz_count_13820 = glam_release!(__active_13762_nnz_count_13820, glam_args)
                            _active_13762 = glam_release!(_active_13762, glam_args)
                            _active_13762 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_reached_13751_new_13772, 0), ))
                            __active_13762_nnz_count_13820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_nnz_count_13820, ) = kernel_25fb4f292dbf46f0aa8caeaeac96d0dc(__D_reached_13751_new_13772, __D_bucket_13731_prev_13761, D, _lo_13749, _hi_13750, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _start_13730, _active_13762, __active_13762_nnz_count_13820, finch_size(__D_reached_13751_new_13772, 0))
                            __active_13762_use_dense_13821 = glam_release!(__active_13762_use_dense_13821, glam_args)
                            __active_13762_stored_13825 = glam_nnz(_active_13762, __active_13762_nnz_count_13820, 0)
                            __active_13762_size_13826 = glam_size(_active_13762, 0)
                            __active_13762_use_dense_13821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13762_to_sparse_13827 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_to_sparse_13827, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_aecd578db95a4061b8df7ccf8531a257(__active_13762_stored_13825, __active_13762_size_13826, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_use_dense_13821, __active_13762_to_sparse_13827)
                            __active_13762_size_13826 = glam_release!(__active_13762_size_13826, glam_args)
                            __active_13762_stored_13825 = glam_release!(__active_13762_stored_13825, glam_args)
                            if __active_13762_to_sparse_13827[]
                                __active_13762_to_sparse_13827 = glam_release!(__active_13762_to_sparse_13827, glam_args)
                                __active_13762_alt_13817 = glam_release!(__active_13762_alt_13817, glam_args)
                                __active_13762_alt_13817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13762, 0), ))
                                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_211a731f2e3b411d9e3566d2591e9df9(_active_13762, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_alt_13817, finch_size(_active_13762, 0))
                            else
                                __active_13762_to_sparse_13827 = glam_release!(__active_13762_to_sparse_13827, glam_args)
                            end
                        else
                            __active_13762_alt_13817 = glam_release!(__active_13762_alt_13817, glam_args)
                            __active_13762_alt_13817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_13751_new_13772, 0), ))
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_760a3bba7c24414d9fb69700a7d8c926(__D_reached_13751_new_13772, __D_bucket_13731_prev_13761, D, _lo_13749, _hi_13750, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _start_13730, __active_13762_alt_13817, finch_size(__D_reached_13751_new_13772, 0))
                        end
                    else
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_6e26710aad1349b8a33f1f3110bbbf79(D, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, finch_size(D, 0))
                        __active_13762_size_13822 = glam_size(_active_13762, 0)
                        ___D_reached_13751_new_13772_stored_13823 = glam_dimension_size(___D_reached_13751_new_13772_alt_13829, 0)
                        __active_13762_est_13824 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                        __active_13762_use_dense_13821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_5fc87b39eacc49edaaea82ee954bc2d1(___D_reached_13751_new_13772_stored_13823, __active_13762_size_13822, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_est_13824, __active_13762_use_dense_13821)
                        ___D_reached_13751_new_13772_stored_13823 = glam_release!(___D_reached_13751_new_13772_stored_13823, glam_args)
                        __active_13762_est_13824 = glam_release!(__active_13762_est_13824, glam_args)
                        __active_13762_size_13822 = glam_release!(__active_13762_size_13822, glam_args)
                        if __active_13762_use_dense_13821[]
                            __active_13762_nnz_count_13820 = glam_release!(__active_13762_nnz_count_13820, glam_args)
                            _active_13762 = glam_release!(_active_13762, glam_args)
                            _active_13762 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13751_new_13772_alt_13829, 0), ))
                            __active_13762_nnz_count_13820 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_nnz_count_13820, ) = kernel_f146dd65218245919de8fb1ea7c197ae(___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, D, _lo_13749, _hi_13750, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _start_13730, _active_13762, __active_13762_nnz_count_13820, finch_size(___D_reached_13751_new_13772_alt_13829, 0))
                            __active_13762_use_dense_13821 = glam_release!(__active_13762_use_dense_13821, glam_args)
                            __active_13762_stored_13825 = glam_nnz(_active_13762, __active_13762_nnz_count_13820, 0)
                            __active_13762_size_13826 = glam_size(_active_13762, 0)
                            __active_13762_use_dense_13821 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            __active_13762_to_sparse_13827 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_to_sparse_13827, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_aecd578db95a4061b8df7ccf8531a257(__active_13762_stored_13825, __active_13762_size_13826, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_use_dense_13821, __active_13762_to_sparse_13827)
                            __active_13762_size_13826 = glam_release!(__active_13762_size_13826, glam_args)
                            __active_13762_stored_13825 = glam_release!(__active_13762_stored_13825, glam_args)
                            if __active_13762_to_sparse_13827[]
                                __active_13762_to_sparse_13827 = glam_release!(__active_13762_to_sparse_13827, glam_args)
                                __active_13762_alt_13817 = glam_release!(__active_13762_alt_13817, glam_args)
                                __active_13762_alt_13817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13762, 0), ))
                                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_211a731f2e3b411d9e3566d2591e9df9(_active_13762, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_alt_13817, finch_size(_active_13762, 0))
                            else
                                __active_13762_to_sparse_13827 = glam_release!(__active_13762_to_sparse_13827, glam_args)
                            end
                        else
                            __active_13762_alt_13817 = glam_release!(__active_13762_alt_13817, glam_args)
                            __active_13762_alt_13817 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_13751_new_13772_alt_13829, 0), ))
                            (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_d21387b31d224ca1b4039f535ede8f1f(___D_reached_13751_new_13772_alt_13829, __D_bucket_13731_prev_13761, D, _lo_13749, _hi_13750, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _start_13730, __active_13762_alt_13817, finch_size(___D_reached_13751_new_13772_alt_13829, 0))
                        end
                    end
                    __active_13762_in_dense_13819 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_dense_13819, __active_13762_use_dense_13821, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_55aab3bc241643f3848440bf7b43f8f0(__active_13762_use_dense_13821, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_in_dense_13819)
                    if __active_13762_use_dense_13821[]
                        __active_13762_use_dense_13821 = glam_release!(__active_13762_use_dense_13821, glam_args)
                        _changed_13773 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_dense_13819, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _changed_13773, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_5544887a9dcd4d0e8b882f70ba1c3de3(_active_13762, D, _lo_13749, _hi_13750, __D_bucket_13731_prev_13761, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_dense_13819, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _start_13730, _changed_13773, finch_size(_active_13762, 0))
                    else
                        __active_13762_use_dense_13821 = glam_release!(__active_13762_use_dense_13821, glam_args)
                        _changed_13773 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                        (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_bucket_13731_prev_13761, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_dense_13819, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _changed_13773, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_87f695657d2e48dfae3c06cafb54c15d(__active_13762_alt_13817, D, _lo_13749, _hi_13750, __D_bucket_13731_prev_13761, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_in_dense_13819, _G_H_13736, _G_L_13733, _active_13762, _bucket_13747, _delta_13729, _start_13730, _changed_13773, finch_size(__active_13762_alt_13817, 0))
                    end
                end
                _changed_13773 = glam_release!(_changed_13773, glam_args)
                __active_13762_in_alt_13828 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, __active_13762_in_alt_13828, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_6be469b6c24a49979d66169bc6771d44(__active_13762_in_dense_13819, ___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_dense_13831, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __active_13762_in_alt_13828)
                __D_bucket_13731_prev_13761 = glam_release!(__D_bucket_13731_prev_13761, glam_args)
                __active_13762_in_dense_13819 = glam_release!(__active_13762_in_dense_13819, glam_args)
                __active_13762_nnz_count_13820 = glam_release!(__active_13762_nnz_count_13820, glam_args)
                _active_13762 = glam_release!(_active_13762, glam_args)
                if __active_13762_in_alt_13828[]
                    __active_13762_in_alt_13828 = glam_release!(__active_13762_in_alt_13828, glam_args)
                else
                    __active_13762_in_alt_13828 = glam_release!(__active_13762_in_alt_13828, glam_args)
                end
                ___D_reached_13751_new_13772_in_alt_13851 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13751_new_13772_alt_13829, ___D_reached_13751_new_13772_in_alt_13851, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ) = kernel_64bacb74bef64cb390d5a12b67b05dd3(___D_reached_13751_new_13772_in_dense_13831, ___D_reached_13751_new_13772_alt_13829, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_in_alt_13851)
                ___D_reached_13751_new_13772_in_dense_13831 = glam_release!(___D_reached_13751_new_13772_in_dense_13831, glam_args)
                if ___D_reached_13751_new_13772_in_alt_13851[]
                    ___D_reached_13751_new_13772_in_alt_13851 = glam_release!(___D_reached_13751_new_13772_in_alt_13851, glam_args)
                    ___D_reached_13751_new_13772_nnz_count_13832 = glam_release!(___D_reached_13751_new_13772_nnz_count_13832, glam_args)
                    __D_reached_13751_new_13772 = glam_release!(__D_reached_13751_new_13772, glam_args)
                    __D_reached_13751_new_13772 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(___D_reached_13751_new_13772_alt_13829, 0), ))
                    ___D_reached_13751_new_13772_nnz_count_13832 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (___D_reached_13751_new_13772_alt_13829, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, ___D_reached_13751_new_13772_nnz_count_13832, ) = kernel_d841c8d2223c448092d5b1ac2695f023(___D_reached_13751_new_13772_alt_13829, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _delta_13729, _hi_13750, _lo_13749, _start_13730, D, __D_reached_13751_new_13772, ___D_reached_13751_new_13772_nnz_count_13832, finch_size(___D_reached_13751_new_13772_alt_13829, 0))
                else
                    ___D_reached_13751_new_13772_in_alt_13851 = glam_release!(___D_reached_13751_new_13772_in_alt_13851, glam_args)
                end
                _D_bucket_13731 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
                _D_reached_heavy_13753 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), ))
                _remaining_13748 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _condition_13755 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (___D_reached_13751_new_13772_alt_13829, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_H_13736, _G_L_13733, _bucket_13747, _condition_13755, _delta_13729, _start_13730, D, ) = kernel_d36a7be601984ccab94e8d6915a4221b(D, _lo_13749, _hi_13750, _G_H_13736, _bucket_13747, _start_13730, _delta_13729, ___D_reached_13751_new_13772_alt_13829, __D_reached_13751_new_13772, __G_L_13733_stored_13837, __G_L_13733_stored_13846, __active_13762_alt_13817, _G_L_13733, _D_bucket_13731, _D_reached_heavy_13753, _remaining_13748, _condition_13755, finch_size(D, 0))
                _D_bucket_13731 = glam_release!(_D_bucket_13731, glam_args)
                _D_reached_heavy_13753 = glam_release!(_D_reached_heavy_13753, glam_args)
                _hi_13750 = glam_release!(_hi_13750, glam_args)
                _lo_13749 = glam_release!(_lo_13749, glam_args)
                _remaining_13748 = glam_release!(_remaining_13748, glam_args)
            end
            _condition_13755 = glam_release!(_condition_13755, glam_args)
            ___D_reached_13751_new_13772_alt_13829 = glam_release!(___D_reached_13751_new_13772_alt_13829, glam_args)
            ___D_reached_13751_new_13772_nnz_count_13832 = glam_release!(___D_reached_13751_new_13772_nnz_count_13832, glam_args)
            __D_reached_13751_new_13772 = glam_release!(__D_reached_13751_new_13772, glam_args)
            __G_L_13733_stored_13837 = glam_release!(__G_L_13733_stored_13837, glam_args)
            __G_L_13733_stored_13846 = glam_release!(__G_L_13733_stored_13846, glam_args)
            __active_13762_alt_13817 = glam_release!(__active_13762_alt_13817, glam_args)
            _G_H_13736 = glam_release!(_G_H_13736, glam_args)
            _G_L_13733 = glam_release!(_G_L_13733, glam_args)
            _bucket_13747 = glam_release!(_bucket_13747, glam_args)
            _delta_13729 = glam_release!(_delta_13729, glam_args)
            _start_13730 = glam_release!(_start_13730, glam_args)
        end
    else
        _condition_13758 = glam_release!(_condition_13758, glam_args)
        _active_13766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        _D_prev_13765 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(D, 0), ))
        __active_13766_nnz_count_13855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        (_D_prev_13765, _active_13766, D, D_new, G, __active_13766_nnz_count_13855, ) = kernel_0a8cbe7d738d48608474644b62338218(D, D_new, G, _active_13766, _D_prev_13765, __active_13766_nnz_count_13855, finch_size(D, 0))
        _init_arg_13781 = glam_size(D_new, 0)
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_13777 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13781[]))), Int(_init_arg_13781[])))
        _init_arg_13781 = glam_release!(_init_arg_13781, glam_args)
        __D_new_new_13777_nnz_count_13868 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_13778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (_D_new_new_13777, _D_prev_13765, _active_13766, _changed_13778, D, G, ) = kernel_c6286580ac9f40818d951fa8e130f082(_D_new_new_13777, _D_prev_13765, _active_13766, D, G, _changed_13778)
        _init_arg_13853 = glam_size(_active_13766, 0)
        __active_13766_alt_13852 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13853[]))), Int(_init_arg_13853[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13853[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13853 = glam_release!(_init_arg_13853, glam_args)
        __active_13766_in_dense_13854 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _D_prev_13765, _active_13766, _changed_13778, D, G, ) = kernel_28c200e0fc4e4b5f883139b26c149702(__active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _active_13766, _changed_13778, D, G, __active_13766_in_dense_13854)
        _init_arg_13866 = glam_size(_D_new_new_13777, 0)
        __D_new_new_13777_alt_13865 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_13866[]))), Int(_init_arg_13866[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_13866[])), Finch.PlusOneVector(Int64[])))
        _init_arg_13866 = glam_release!(_init_arg_13866, glam_args)
        __D_new_new_13777_in_dense_13867 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _D_prev_13765, _active_13766, _changed_13778, D, G, ) = kernel_7e04adf162874a95be2741bd78dbb423(__D_new_new_13777_alt_13865, __active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _D_prev_13765, _active_13766, _changed_13778, D, G, __D_new_new_13777_in_dense_13867)
        _G_stored_13873 = glam_dimension_size(G, 1)
        _G_stored_13882 = glam_dimension_size(G, 1)
        while _changed_13778[]
            _changed_13778 = glam_release!(_changed_13778, glam_args)
            __D_new_new_13777_in_dense_13867 = glam_release!(__D_new_new_13777_in_dense_13867, glam_args)
            if __active_13766_in_dense_13854[]
                __active_13766_in_dense_13854 = glam_release!(__active_13766_in_dense_13854, glam_args)
                __D_new_new_13777_size_13870 = glam_size(_D_new_new_13777, 0)
                __active_13766_stored_13871 = glam_nnz(_active_13766, __active_13766_nnz_count_13855, 0)
                _G_size_13872 = glam_size(G, 0)
                __D_new_new_13777_est_13874 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13777_use_dense_13869 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_4a35be3797604c78b55a22816ecbf469(__active_13766_stored_13871, _G_size_13872, _G_stored_13873, __D_new_new_13777_size_13870, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_est_13874, __D_new_new_13777_use_dense_13869)
                __D_new_new_13777_est_13874 = glam_release!(__D_new_new_13777_est_13874, glam_args)
                __D_new_new_13777_size_13870 = glam_release!(__D_new_new_13777_size_13870, glam_args)
                __active_13766_stored_13871 = glam_release!(__active_13766_stored_13871, glam_args)
                _G_size_13872 = glam_release!(_G_size_13872, glam_args)
                if __D_new_new_13777_use_dense_13869[]
                    __D_new_new_13777_nnz_count_13868 = glam_release!(__D_new_new_13777_nnz_count_13868, glam_args)
                    _D_new_new_13777 = glam_release!(_D_new_new_13777, glam_args)
                    _D_new_new_13777 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13777_nnz_count_13868 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_nnz_count_13868, ) = kernel_58f3eb928b244f1f87b324e9f9ba2397(_active_13766, G, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_prev_13765, _G_stored_13873, _G_stored_13882, D, _D_new_new_13777, __D_new_new_13777_nnz_count_13868, finch_size(_active_13766, 0), finch_size(G, 1))
                    __D_new_new_13777_use_dense_13869 = glam_release!(__D_new_new_13777_use_dense_13869, glam_args)
                    __D_new_new_13777_stored_13875 = glam_nnz(_D_new_new_13777, __D_new_new_13777_nnz_count_13868, 0)
                    __D_new_new_13777_size_13876 = glam_size(_D_new_new_13777, 0)
                    __D_new_new_13777_use_dense_13869 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13777_to_sparse_13877 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_to_sparse_13877, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_3fde7381318d48168c9afb85199afc17(__D_new_new_13777_stored_13875, __D_new_new_13777_size_13876, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_use_dense_13869, __D_new_new_13777_to_sparse_13877)
                    __D_new_new_13777_size_13876 = glam_release!(__D_new_new_13777_size_13876, glam_args)
                    __D_new_new_13777_stored_13875 = glam_release!(__D_new_new_13777_stored_13875, glam_args)
                    if __D_new_new_13777_to_sparse_13877[]
                        __D_new_new_13777_to_sparse_13877 = glam_release!(__D_new_new_13777_to_sparse_13877, glam_args)
                        __D_new_new_13777_alt_13865 = glam_release!(__D_new_new_13777_alt_13865, glam_args)
                        __D_new_new_13777_alt_13865 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13777, 0), ))
                        (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_1eeb7363e6c247c0984cd2db60baf4a3(_D_new_new_13777, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_alt_13865, finch_size(_D_new_new_13777, 0))
                    else
                        __D_new_new_13777_to_sparse_13877 = glam_release!(__D_new_new_13777_to_sparse_13877, glam_args)
                    end
                else
                    __D_new_new_13777_alt_13865 = glam_release!(__D_new_new_13777_alt_13865, glam_args)
                    __D_new_new_13777_alt_13865 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_592fcb1eeee54f50a587f3944509ae1b(_active_13766, G, __D_new_new_13777_use_dense_13869, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, D, __D_new_new_13777_alt_13865, finch_size(_active_13766, 0), finch_size(G, 1))
                end
                __D_new_new_13777_in_dense_13867 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_a47f654f2b304d30bcfbbd5adef9e511(__D_new_new_13777_use_dense_13869, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_in_dense_13867)
                __D_new_new_13777_use_dense_13869 = glam_release!(__D_new_new_13777_use_dense_13869, glam_args)
            else
                __active_13766_in_dense_13854 = glam_release!(__active_13766_in_dense_13854, glam_args)
                __D_new_new_13777_size_13879 = glam_size(_D_new_new_13777, 0)
                ___active_13766_alt_13852_stored_13880 = glam_dimension_size(__active_13766_alt_13852, 0)
                _G_size_13881 = glam_size(G, 0)
                __D_new_new_13777_est_13883 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_13777_use_dense_13878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13878, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_b71cde482a6d479fa52cd0772e578562(___active_13766_alt_13852_stored_13880, _G_size_13881, _G_stored_13882, __D_new_new_13777_size_13879, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _active_13766, D, G, __D_new_new_13777_est_13883, __D_new_new_13777_use_dense_13878)
                ___active_13766_alt_13852_stored_13880 = glam_release!(___active_13766_alt_13852_stored_13880, glam_args)
                __D_new_new_13777_est_13883 = glam_release!(__D_new_new_13777_est_13883, glam_args)
                __D_new_new_13777_size_13879 = glam_release!(__D_new_new_13777_size_13879, glam_args)
                _G_size_13881 = glam_release!(_G_size_13881, glam_args)
                if __D_new_new_13777_use_dense_13878[]
                    __D_new_new_13777_nnz_count_13868 = glam_release!(__D_new_new_13777_nnz_count_13868, glam_args)
                    _D_new_new_13777 = glam_release!(_D_new_new_13777, glam_args)
                    _D_new_new_13777 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(G, 1), ))
                    __D_new_new_13777_nnz_count_13868 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_nnz_count_13868, ) = kernel_60231e5a6ec04998b67a01251f993e84(__active_13766_alt_13852, G, __D_new_new_13777_alt_13865, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, _D_new_new_13777, __D_new_new_13777_nnz_count_13868, finch_size(__active_13766_alt_13852, 0), finch_size(G, 1))
                    __D_new_new_13777_use_dense_13878 = glam_release!(__D_new_new_13777_use_dense_13878, glam_args)
                    __D_new_new_13777_stored_13884 = glam_nnz(_D_new_new_13777, __D_new_new_13777_nnz_count_13868, 0)
                    __D_new_new_13777_size_13885 = glam_size(_D_new_new_13777, 0)
                    __D_new_new_13777_use_dense_13878 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __D_new_new_13777_to_sparse_13886 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_to_sparse_13886, __D_new_new_13777_use_dense_13878, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_3fde7381318d48168c9afb85199afc17(__D_new_new_13777_stored_13884, __D_new_new_13777_size_13885, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_use_dense_13878, __D_new_new_13777_to_sparse_13886)
                    __D_new_new_13777_size_13885 = glam_release!(__D_new_new_13777_size_13885, glam_args)
                    __D_new_new_13777_stored_13884 = glam_release!(__D_new_new_13777_stored_13884, glam_args)
                    if __D_new_new_13777_to_sparse_13886[]
                        __D_new_new_13777_to_sparse_13886 = glam_release!(__D_new_new_13777_to_sparse_13886, glam_args)
                        __D_new_new_13777_alt_13865 = glam_release!(__D_new_new_13777_alt_13865, glam_args)
                        __D_new_new_13777_alt_13865 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13777, 0), ))
                        (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13878, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_1eeb7363e6c247c0984cd2db60baf4a3(_D_new_new_13777, __D_new_new_13777_use_dense_13878, __active_13766_alt_13852, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_alt_13865, finch_size(_D_new_new_13777, 0))
                    else
                        __D_new_new_13777_to_sparse_13886 = glam_release!(__D_new_new_13777_to_sparse_13886, glam_args)
                    end
                else
                    __D_new_new_13777_alt_13865 = glam_release!(__D_new_new_13777_alt_13865, glam_args)
                    __D_new_new_13777_alt_13865 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(G, 1), ))
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_use_dense_13878, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_d8572711e3294d2c8997faa586486dc6(__active_13766_alt_13852, G, __D_new_new_13777_use_dense_13878, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, __D_new_new_13777_alt_13865, finch_size(__active_13766_alt_13852, 0), finch_size(G, 1))
                end
                __D_new_new_13777_in_dense_13867 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_a47f654f2b304d30bcfbbd5adef9e511(__D_new_new_13777_use_dense_13878, __D_new_new_13777_alt_13865, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __D_new_new_13777_in_dense_13867)
                __D_new_new_13777_use_dense_13878 = glam_release!(__D_new_new_13777_use_dense_13878, glam_args)
            end
            if __D_new_new_13777_in_dense_13867[]
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_fcb361f612244924a14f8787aa64be4e(D, _D_new_new_13777, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, G, finch_size(D, 0))
                __active_13766_size_13857 = glam_size(_active_13766, 0)
                _D_stored_13858 = glam_dimension_size(D, 0)
                __D_new_new_13777_stored_13859 = glam_nnz(_D_new_new_13777, __D_new_new_13777_nnz_count_13868, 0)
                __active_13766_est_13860 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13766_use_dense_13856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_255a3699240f41ab83e9d2c1727bbd71(_D_stored_13858, __D_new_new_13777_stored_13859, __active_13766_size_13857, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_est_13860, __active_13766_use_dense_13856)
                __D_new_new_13777_stored_13859 = glam_release!(__D_new_new_13777_stored_13859, glam_args)
                __active_13766_est_13860 = glam_release!(__active_13766_est_13860, glam_args)
                __active_13766_size_13857 = glam_release!(__active_13766_size_13857, glam_args)
                _D_stored_13858 = glam_release!(_D_stored_13858, glam_args)
                if __active_13766_use_dense_13856[]
                    __active_13766_nnz_count_13855 = glam_release!(__active_13766_nnz_count_13855, glam_args)
                    _active_13766 = glam_release!(_active_13766, glam_args)
                    _active_13766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(_D_new_new_13777, 0), ))
                    __active_13766_nnz_count_13855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_nnz_count_13855, ) = kernel_76a2b5dbd3b94b2aaaac73eb59a860c6(_D_new_new_13777, _D_prev_13765, D, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _G_stored_13873, _G_stored_13882, G, _active_13766, __active_13766_nnz_count_13855, finch_size(_D_new_new_13777, 0))
                    __active_13766_use_dense_13856 = glam_release!(__active_13766_use_dense_13856, glam_args)
                    __active_13766_stored_13861 = glam_nnz(_active_13766, __active_13766_nnz_count_13855, 0)
                    __active_13766_size_13862 = glam_size(_active_13766, 0)
                    __active_13766_use_dense_13856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13766_to_sparse_13863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_to_sparse_13863, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_94d7c4c3d9e14334aaf49e7f79825152(__active_13766_stored_13861, __active_13766_size_13862, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_use_dense_13856, __active_13766_to_sparse_13863)
                    __active_13766_size_13862 = glam_release!(__active_13766_size_13862, glam_args)
                    __active_13766_stored_13861 = glam_release!(__active_13766_stored_13861, glam_args)
                    if __active_13766_to_sparse_13863[]
                        __active_13766_to_sparse_13863 = glam_release!(__active_13766_to_sparse_13863, glam_args)
                        __active_13766_alt_13852 = glam_release!(__active_13766_alt_13852, glam_args)
                        __active_13766_alt_13852 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13766, 0), ))
                        (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_9f6f3a8188184322a8217289c44970c0(_active_13766, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, D, G, __active_13766_alt_13852, finch_size(_active_13766, 0))
                    else
                        __active_13766_to_sparse_13863 = glam_release!(__active_13766_to_sparse_13863, glam_args)
                    end
                else
                    __active_13766_alt_13852 = glam_release!(__active_13766_alt_13852, glam_args)
                    __active_13766_alt_13852 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_13777, 0), ))
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_bd2cf9b7b4be405994d90aadeb0825e0(_D_new_new_13777, _D_prev_13765, D, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_use_dense_13856, _G_stored_13873, _G_stored_13882, _active_13766, G, __active_13766_alt_13852, finch_size(_D_new_new_13777, 0))
                end
            else
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_7e01d4761de04f0b87ddc231e7f69c54(D, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, G, finch_size(D, 0))
                __active_13766_size_13857 = glam_size(_active_13766, 0)
                _D_stored_13858 = glam_dimension_size(D, 0)
                __D_new_new_13777_stored_13859 = glam_dimension_size(__D_new_new_13777_alt_13865, 0)
                __active_13766_est_13860 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_13766_use_dense_13856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_255a3699240f41ab83e9d2c1727bbd71(_D_stored_13858, __D_new_new_13777_stored_13859, __active_13766_size_13857, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_est_13860, __active_13766_use_dense_13856)
                __D_new_new_13777_stored_13859 = glam_release!(__D_new_new_13777_stored_13859, glam_args)
                __active_13766_est_13860 = glam_release!(__active_13766_est_13860, glam_args)
                __active_13766_size_13857 = glam_release!(__active_13766_size_13857, glam_args)
                _D_stored_13858 = glam_release!(_D_stored_13858, glam_args)
                if __active_13766_use_dense_13856[]
                    __active_13766_nnz_count_13855 = glam_release!(__active_13766_nnz_count_13855, glam_args)
                    _active_13766 = glam_release!(_active_13766, glam_args)
                    _active_13766 = glam_acquire(glam_alloc_6, GLAM_POOL_6, (finch_size(__D_new_new_13777_alt_13865, 0), ))
                    __active_13766_nnz_count_13855 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_nnz_count_13855, ) = kernel_c6e2274fcac24f03b4065ec0efc10197(__D_new_new_13777_alt_13865, _D_prev_13765, D, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _G_stored_13873, _G_stored_13882, G, _active_13766, __active_13766_nnz_count_13855, finch_size(__D_new_new_13777_alt_13865, 0))
                    __active_13766_use_dense_13856 = glam_release!(__active_13766_use_dense_13856, glam_args)
                    __active_13766_stored_13861 = glam_nnz(_active_13766, __active_13766_nnz_count_13855, 0)
                    __active_13766_size_13862 = glam_size(_active_13766, 0)
                    __active_13766_use_dense_13856 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    __active_13766_to_sparse_13863 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_to_sparse_13863, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_94d7c4c3d9e14334aaf49e7f79825152(__active_13766_stored_13861, __active_13766_size_13862, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_use_dense_13856, __active_13766_to_sparse_13863)
                    __active_13766_size_13862 = glam_release!(__active_13766_size_13862, glam_args)
                    __active_13766_stored_13861 = glam_release!(__active_13766_stored_13861, glam_args)
                    if __active_13766_to_sparse_13863[]
                        __active_13766_to_sparse_13863 = glam_release!(__active_13766_to_sparse_13863, glam_args)
                        __active_13766_alt_13852 = glam_release!(__active_13766_alt_13852, glam_args)
                        __active_13766_alt_13852 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_13766, 0), ))
                        (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_9f6f3a8188184322a8217289c44970c0(_active_13766, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, D, G, __active_13766_alt_13852, finch_size(_active_13766, 0))
                    else
                        __active_13766_to_sparse_13863 = glam_release!(__active_13766_to_sparse_13863, glam_args)
                    end
                else
                    __active_13766_alt_13852 = glam_release!(__active_13766_alt_13852, glam_args)
                    __active_13766_alt_13852 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_13777_alt_13865, 0), ))
                    (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_8d083d8e35444e488122da6a34d8bb2c(__D_new_new_13777_alt_13865, _D_prev_13765, D, __D_new_new_13777_in_dense_13867, __active_13766_use_dense_13856, _D_new_new_13777, _G_stored_13873, _G_stored_13882, _active_13766, G, __active_13766_alt_13852, finch_size(__D_new_new_13777_alt_13865, 0))
                end
            end
            __active_13766_in_dense_13854 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
            (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_in_dense_13854, __active_13766_use_dense_13856, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, ) = kernel_179a1e9c62da46f791e701cdf88cc820(__active_13766_use_dense_13856, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, D, G, __active_13766_in_dense_13854)
            if __active_13766_use_dense_13856[]
                __active_13766_use_dense_13856 = glam_release!(__active_13766_use_dense_13856, glam_args)
                _changed_13778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, _changed_13778, D, G, ) = kernel_525c50c3665b498c889414c0405b4086(_active_13766, D, _D_prev_13765, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _G_stored_13873, _G_stored_13882, G, _changed_13778, finch_size(_active_13766, 0))
            else
                __active_13766_use_dense_13856 = glam_release!(__active_13766_use_dense_13856, glam_args)
                _changed_13778 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
                (__D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_alt_13852, __active_13766_in_dense_13854, _D_new_new_13777, _D_prev_13765, _G_stored_13873, _G_stored_13882, _active_13766, _changed_13778, D, G, ) = kernel_b9981199b15349f488147d2fcbec3814(__active_13766_alt_13852, D, _D_prev_13765, __D_new_new_13777_alt_13865, __D_new_new_13777_in_dense_13867, __active_13766_in_dense_13854, _D_new_new_13777, _G_stored_13873, _G_stored_13882, _active_13766, G, _changed_13778, finch_size(__active_13766_alt_13852, 0))
            end
        end
        _changed_13778 = glam_release!(_changed_13778, glam_args)
        __active_13766_in_alt_13864 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13777_in_dense_13867, __active_13766_in_alt_13864, D, ) = kernel_b1a4f02982d94f6b9440d510cbede3ec(__active_13766_in_dense_13854, __D_new_new_13777_in_dense_13867, D, __active_13766_in_alt_13864)
        __D_new_new_13777_alt_13865 = glam_release!(__D_new_new_13777_alt_13865, glam_args)
        __D_new_new_13777_nnz_count_13868 = glam_release!(__D_new_new_13777_nnz_count_13868, glam_args)
        __active_13766_alt_13852 = glam_release!(__active_13766_alt_13852, glam_args)
        __active_13766_in_dense_13854 = glam_release!(__active_13766_in_dense_13854, glam_args)
        __active_13766_nnz_count_13855 = glam_release!(__active_13766_nnz_count_13855, glam_args)
        _D_new_new_13777 = glam_release!(_D_new_new_13777, glam_args)
        _D_prev_13765 = glam_release!(_D_prev_13765, glam_args)
        _G_stored_13873 = glam_release!(_G_stored_13873, glam_args)
        _G_stored_13882 = glam_release!(_G_stored_13882, glam_args)
        _active_13766 = glam_release!(_active_13766, glam_args)
        if __active_13766_in_alt_13864[]
            __active_13766_in_alt_13864 = glam_release!(__active_13766_in_alt_13864, glam_args)
        else
            __active_13766_in_alt_13864 = glam_release!(__active_13766_in_alt_13864, glam_args)
        end
        __D_new_new_13777_in_alt_13887 = glam_acquire(glam_alloc_2, GLAM_POOL_2, ())
        (__D_new_new_13777_in_alt_13887, D, ) = kernel_e6c6baadc7304a80a4fdaa0598a3d097(__D_new_new_13777_in_dense_13867, D, __D_new_new_13777_in_alt_13887)
        __D_new_new_13777_in_dense_13867 = glam_release!(__D_new_new_13777_in_dense_13867, glam_args)
        if __D_new_new_13777_in_alt_13887[]
            __D_new_new_13777_in_alt_13887 = glam_release!(__D_new_new_13777_in_alt_13887, glam_args)
        else
            __D_new_new_13777_in_alt_13887 = glam_release!(__D_new_new_13777_in_alt_13887, glam_args)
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
