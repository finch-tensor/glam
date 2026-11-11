module Glam_multi_source_sssp

using Finch

const GLAM_ARG_NAMES = ("G", "S", )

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
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19331 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19332 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#19331, #init_arg#19332, G, S
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9e3232848bbc408991786edee3b2867a_scalars(v0,v1,v2,v3)
        v2[] := finch_size(v0,0)
        v3[] := finch_size(v1,0)
        return v2,v3,v1,v0
    end
end)

function kernel_9e3232848bbc408991786edee3b2867a(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_9e3232848bbc408991786edee3b2867a_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 1
# arguments: S :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=False)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19365 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19366 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #condition#19366, D, D_new, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(false, Bool[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{true, Bool}(true)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = 1
        v7 = 1
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_1870b3da6a0e4e6b909bed74c5ea4a09_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        for v14 = 1:v6
            for v15 = 1:v7
                v3[v15,v14] <<Finch.initwrite(Inf)>>= ifelse(v0[v15,v14],0.0,Inf)
            end
        end
        v4 .= true
        for v16 = 1:v8
            for v17 = 1:v9
                v4[] &= (0 <= v1[v17,v16])
            end
        end
        v5 .= false
        v5[] <<Finch.initwrite(false)>>= v4[]
        return v5,v3,v2,v1
    end
end)

function kernel_1870b3da6a0e4e6b909bed74c5ea4a09(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{true, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_results = kernel_1870b3da6a0e4e6b909bed74c5ea4a09_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #init_arg#19336 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19337 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #delta#19333, #init_arg#19336, #init_arg#19337, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = 1
        v7 = 1
    Finch.@finch_kernel function kernel_c095e773a997422aad45d4f0acbaba95_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v2[] := 2.0
        v3 .= Inf
        for v10 = 1:v6
            for v11 = 1:v7
                v3[] <<min>>= v0[v11,v10]
            end
        end
        v4[] := finch_size(v0,0)
        v5[] := finch_size(v0,1)
        return v2,v4,v5,v3,v0,v1
    end
end)

function kernel_c095e773a997422aad45d4f0acbaba95(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_results = kernel_c095e773a997422aad45d4f0acbaba95_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 3
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #ok#19344 :: FiberTensorFType(ElementLevelFType(fv=True)), #condition#19364 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: #D_bucket#19335, #condition#19364, #delta#19333, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{true, Bool}(true)
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = 1
        v8 = 1
    Finch.@finch_kernel function kernel_94b8416588fe464daa6ff51da9808c87_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v5 .= true
        for v13 = 1:v7
            for v14 = 1:v8
                let v15 = v0[v14,v13]
                    v5[] &= Finch.or(isequal(v15,Inf),!((v1[] <= v15)))
                end
            end
        end
        v6 .= false
        v6[] <<Finch.initwrite(false)>>= v5[]
        return v2,v6,v1,v3,v4,v0
    end
end)

function kernel_94b8416588fe464daa6ff51da9808c87(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{true, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_results = kernel_94b8416588fe464daa6ff51da9808c87_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 4
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19350 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19351 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#19335, #delta#19333, #init_arg#19350, #init_arg#19351, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_628ebe95649e468b8c729de34456cb7b_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := finch_size(v0,0)
        v6[] := finch_size(v0,1)
        return v1,v2,v5,v6,v3,v0,v4
    end
end)

function kernel_628ebe95649e468b8c729de34456cb7b(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_628ebe95649e468b8c729de34456cb7b_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 5
# arguments: #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19349 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19346 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19352 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19377 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19378 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#19349, #bucket#19345, #condition#19352, #delta#19333, #init_arg#19377, #init_arg#19378, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{Inf, Float64}(Inf)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d20fe1c4ba1a4c75979000df22074700_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v6[] := 0
        v7[] := 1
        v8 .= false
        v8[] <<Finch.initwrite(false)>>= (v7[] > 0)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v6,v8,v2,v9,v10,v3,v4,v5
    end
end)

function kernel_d20fe1c4ba1a4c75979000df22074700(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{false, Bool}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_d20fe1c4ba1a4c75979000df22074700_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: #D_reached#19349 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19352 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19379 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19380 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #active#19368, #bucket#19345, #condition#19352, #delta#19333, #init_arg#19379, #init_arg#19380, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_edd309592b6444288b5ae3870802886d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_edd309592b6444288b5ae3870802886d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_edd309592b6444288b5ae3870802886d_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 7
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19352 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19394 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19395 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#19349_new#19375, #bucket#19345, #condition#19352, #delta#19333, #init_arg#19394, #init_arg#19395, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_9765817bcb6e42f585633d800372ff15_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_9765817bcb6e42f585633d800372ff15(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_9765817bcb6e42f585633d800372ff15_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 8
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19352 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19407 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19408 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#19349_new#19375, ##active#19368_alt#19393, #bucket#19345, #condition#19352, #delta#19333, #init_arg#19407, #init_arg#19408, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3bffb91e550447d7af9fe01bb464c35a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v8,v9,v5,v6,v7
    end
end)

function kernel_3bffb91e550447d7af9fe01bb464c35a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_3bffb91e550447d7af9fe01bb464c35a_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 9
# arguments: #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19376 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_in_dense#19396 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_nnz_count#19397 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_in_dense#19396, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #changed#19376, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G, ##active#19368_nnz_count#19397
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{0, Int64}(0)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_e03b97b3b35f44b399cfa9f77b88f51d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v10[] := (v0[] + (v1[] * v2[]))
        v11[] := (v0[] + ((v1[] + 1) * v2[]))
        v12 .= Inf
        v17 .= 0
        v13 .= Inf
        for v32 = 1:v18
            for v33 = 1:v19
                let v34 = v3[v33,v32]
                    v12[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                    v17[] += !isequal(ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf),Inf)
                    v13[v33,v32] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v34 >= v10[]),(v34 < v11[])),v34,Inf)
                end
            end
        end
        v14[] := true
        v15[] := true
        v16[] := true
        return v4,v16,v13,v5,v6,v15,v7,v8,v12,v1,v14,v2,v11,v10,v0,v3,v9,v17
    end
end)

function kernel_e03b97b3b35f44b399cfa9f77b88f51d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_e03b97b3b35f44b399cfa9f77b88f51d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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

# block kernel 10
# arguments: ##active#19368_stored#19412 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19368_stored#19413 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_est#19415 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_use_dense#19411 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19411, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_387b2a4f5168430d82b9be3e9be1c87f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v8,v9,v10,v11,v12,v13,v14,v15,v2
    end
end)

function kernel_387b2a4f5168430d82b9be3e9be1c87f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_387b2a4f5168430d82b9be3e9be1c87f_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 11
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_nnz_count#19410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G, ###D_reached#19349_new#19375_nnz_count#19410
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_01ea79dd718a480681eb927471348c7d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v4,v5,v6,v0,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_01ea79dd718a480681eb927471348c7d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_01ea79dd718a480681eb927471348c7d_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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

# block kernel 12
# arguments: ###D_reached#19349_new#19375_stored#19416 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_stored#19417 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19411 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_to_sparse#19418 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_to_sparse#19418, ###D_reached#19349_new#19375_use_dense#19411, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7dceaaae70794eb491c9e96daa68c372_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= !(v16[])
        return v3,v17,v16,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_7dceaaae70794eb491c9e96daa68c372(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_7dceaaae70794eb491c9e96daa68c372_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16, glam_s_v17)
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

# block kernel 13
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19411, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_6133c9eb68264ff888153b5ea5b01a03_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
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

function kernel_6133c9eb68264ff888153b5ea5b01a03(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_results = kernel_6133c9eb68264ff888153b5ea5b01a03_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, v14, v15, v16)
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

# block kernel 14
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19411 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19411, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_f07dabd738764db4a067155522bbfd21_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_f07dabd738764db4a067155522bbfd21(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_f07dabd738764db4a067155522bbfd21_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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

# block kernel 15
# arguments: ###D_reached#19349_new#19375_use_dense#19411 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7418dd19c66f4c1cb492afa371a5d7f8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= v0[]
        return v1,v15,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_7418dd19c66f4c1cb492afa371a5d7f8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_7418dd19c66f4c1cb492afa371a5d7f8_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15)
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

# block kernel 16
# arguments: ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#19368_alt#19393_stored#19420 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_est#19422 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19419, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_c14fc3d4d7ab46bdb47e6f830c594619_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v15[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v16[] := (v15[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v16,v6,v4,v0,v7,v3,v8,v9,v10,v11,v12,v13,v14,v2
    end
end)

function kernel_c14fc3d4d7ab46bdb47e6f830c594619(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_c14fc3d4d7ab46bdb47e6f830c594619_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15, glam_s_v16)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    return map(x -> x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 17
# arguments: ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_nnz_count#19410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G, ###D_reached#19349_new#19375_nnz_count#19410
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{Inf, Float64}(Inf)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_2662628cc6f7408bac591c6182f4cb8c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
        v13 .= Inf
        for v29 = 1:v15
            for v30 = 1:v16
                let v31 = v0[v30,v29]
                    if !isequal(v31,Inf)
                        for v32 = 1:v18
                            v13[v32,v29] <<min>>= (v31 + v1[v32,v30])
                        end
                    end
                end
            end
        end
        v14 .= 0
        for v33 = 1:v15
            for v34 = 1:v18
                v14[] += !isequal(v13[v34,v33],Inf)
            end
        end
        return v2,v3,v13,v0,v4,v5,v6,v7,v8,v9,v10,v11,v12,v1,v14
    end
end)

function kernel_2662628cc6f7408bac591c6182f4cb8c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0, Int64}(glam_scalar_value(v14))
    glam_results = kernel_2662628cc6f7408bac591c6182f4cb8c_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, v15, v16, v18)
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

# block kernel 18
# arguments: ###D_reached#19349_new#19375_stored#19423 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_stored#19424 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_to_sparse#19425 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_to_sparse#19425, ###D_reached#19349_new#19375_use_dense#19419, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_7dceaaae70794eb491c9e96daa68c372

# block kernel 19
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19419, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_6133c9eb68264ff888153b5ea5b01a03

# block kernel 20
# arguments: ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_use_dense#19419, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_fd51d8c21fb2426f941dcfec602c1e0a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v18)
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

function kernel_fd51d8c21fb2426f941dcfec602c1e0a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_fd51d8c21fb2426f941dcfec602c1e0a_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v18)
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

# block kernel 21
# arguments: ###D_reached#19349_new#19375_use_dense#19419 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_7418dd19c66f4c1cb492afa371a5d7f8

# block kernel 22
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_268abb94a67e40b3aa22ac2b3e7623cd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_268abb94a67e40b3aa22ac2b3e7623cd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_268abb94a67e40b3aa22ac2b3e7623cd_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 23
# arguments: ###D_reached#19349_new#19375_stored#19399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_stored#19400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_est#19401 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_43a19823f09e4d23aa1304b8f0c079ab_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v18,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_43a19823f09e4d23aa1304b8f0c079ab(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_43a19823f09e4d23aa1304b8f0c079ab_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 24
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_nnz_count#19397 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G, ##active#19368_nnz_count#19397
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_fd24d5651b66403da9bbe69b00c89888_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_fd24d5651b66403da9bbe69b00c89888(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_fd24d5651b66403da9bbe69b00c89888_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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

# block kernel 25
# arguments: ##active#19368_stored#19402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19368_stored#19403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_to_sparse#19404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_to_sparse#19404, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_f401a208759740da8bebb425b91daf86_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v4,v5,v6,v7,v18,v17,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_f401a208759740da8bebb425b91daf86(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_f401a208759740da8bebb425b91daf86_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 26
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_ece520015b7d4afa9c993a28b5fa2900_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_ece520015b7d4afa9c993a28b5fa2900(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_results = kernel_ece520015b7d4afa9c993a28b5fa2900_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, v15, v16, v17)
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

# block kernel 27
# arguments: ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_3a7af56259264594acb49b29b0ae39b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_3a7af56259264594acb49b29b0ae39b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_3a7af56259264594acb49b29b0ae39b7_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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

# block kernel 28
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = 1
        v16 = 1
    Finch.@finch_kernel function kernel_b6451466315d428bb889c52d6eba80a7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        for v29 = 1:v15
            for v30 = 1:v16
                v0[v30,v29] <<min>>= v1[v30,v29]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v0,v14
    end
end)

function kernel_b6451466315d428bb889c52d6eba80a7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_b6451466315d428bb889c52d6eba80a7_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16)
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

# block kernel 29
# arguments: ###D_reached#19349_new#19375_stored#19399 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_stored#19400 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_est#19401 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_43a19823f09e4d23aa1304b8f0c079ab

# block kernel 30
# arguments: ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_nnz_count#19397 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G, ##active#19368_nnz_count#19397
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_36e3b36233934158981e023ca6e24319_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v14 .= Inf
        v15 .= 0
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            v14[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            v15[] += !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v14,v10,v11,v4,v3,v12,v2,v13,v15
    end
end)

function kernel_36e3b36233934158981e023ca6e24319(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_36e3b36233934158981e023ca6e24319_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17)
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

# block kernel 31
# arguments: ##active#19368_stored#19402 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19368_stored#19403 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19368_to_sparse#19404 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_to_sparse#19404, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_f401a208759740da8bebb425b91daf86

# block kernel 32
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
# reuses kernel_ece520015b7d4afa9c993a28b5fa2900

# block kernel 33
# arguments: ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_8e2a368c7dae4041b638f01ab79937f0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v15 .= Inf
        for v30 = 1:v16
            for v31 = 1:v17
                let v32 = v2[v31,v30]
                    let v33 = v1[v31,v30]
                        let v34 = v0[v31,v30]
                            if !isequal(ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf),Inf)
                                v15[v31,v30] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v34,Inf),!isequal(v33,ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf))),ifelse(Finch.and((v32 >= v3[]),(v32 < v4[])),v32,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v15,v7,v8,v9,v10,v11,v12,v4,v3,v13,v2,v14
    end
end)

function kernel_8e2a368c7dae4041b638f01ab79937f0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_8e2a368c7dae4041b638f01ab79937f0_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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

# block kernel 34
# arguments: ##active#19368_use_dense#19398 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_in_dense#19396 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_in_dense#19396, ##active#19368_use_dense#19398, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_fe2b41388a7b48e38098e3a98987eec7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v16,v0,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_fe2b41388a7b48e38098e3a98987eec7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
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
    glam_results = kernel_fe2b41388a7b48e38098e3a98987eec7_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, glam_s_v16)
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

# block kernel 35
# arguments: #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_in_dense#19396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19376 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_in_dense#19396, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #changed#19376, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_513306c2c0054c7ba94c6f219badc584_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v0,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_513306c2c0054c7ba94c6f219badc584(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_513306c2c0054c7ba94c6f219badc584_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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

# block kernel 36
# arguments: ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19347 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19348 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19335_prev#19367 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_in_dense#19396 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19368 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19376 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_bucket#19335_prev#19367, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_in_dense#19396, #G_stored#19414, #G_stored#19421, #active#19368, #bucket#19345, #changed#19376, #delta#19333, #hi#19348, #lo#19347, #start#19334, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{false, Bool}(false)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_8b63d077e3104ef79454492866735bc5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= false
        for v31 = 1:v17
            for v32 = 1:v18
                let v33 = v1[v32,v31]
                    let v34 = v0[v32,v31]
                        if !isequal(v34,Inf)
                            v4[v32,v31] := ifelse(Finch.and((v33 >= v2[]),(v33 < v3[])),v33,Inf)
                        end
                        v16[] |= !isequal(v34,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v0,v8,v9,v10,v11,v12,v16,v13,v3,v2,v14,v1,v15
    end
end)

function kernel_8b63d077e3104ef79454492866735bc5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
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
    glam_results = kernel_8b63d077e3104ef79454492866735bc5_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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

# block kernel 37
# arguments: ##active#19368_in_dense#19396 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_in_alt#19405 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_dense#19409, ##D_reached#19349_new#19375, ##active#19368_alt#19393, ##active#19368_in_alt#19405, #G_stored#19414, #G_stored#19421, #bucket#19345, #delta#19333, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{Inf, Float64}(Inf)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_9392bc92dd0e4130b0a3ac31b5e4544f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v12,v5,v6,v7,v8,v9,v10,v11
    end
end)

function kernel_9392bc92dd0e4130b0a3ac31b5e4544f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_9392bc92dd0e4130b0a3ac31b5e4544f_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12)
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

# block kernel 38
# arguments: ###D_reached#19349_new#19375_in_dense#19409 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_in_alt#19426 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ###D_reached#19349_new#19375_in_alt#19426, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #bucket#19345, #delta#19333, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{Inf, Float64}(Inf)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_46521a5aa403457baac6c2ed78fa3242_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v11,v2,v3,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_46521a5aa403457baac6c2ed78fa3242(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_46521a5aa403457baac6c2ed78fa3242_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 39
# arguments: ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19349_new#19375_nnz_count#19410 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19349_new#19375_alt#19406, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #bucket#19345, #delta#19333, #start#19334, D, G, ###D_reached#19349_new#19375_nnz_count#19410
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{Inf, Float64}(Inf)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_122db60fe10c4c59aeabe43b12432586_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v21 = 1:v11
            for v22 = 1:v12
                let v23 = v0[v22,v21]
                    v9[v22,v21] <<Finch.initwrite(Inf)>>= v23
                    v10[] += !isequal(v23,Inf)
                end
            end
        end
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8,v10
    end
end)

function kernel_122db60fe10c4c59aeabe43b12432586(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_122db60fe10c4c59aeabe43b12432586_scalars(v0, v1, glam_s_v2, glam_s_v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 40
# arguments: #bucket#19345 :: FiberTensorFType(ElementLevelFType(fv=0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19349_new#19375_alt#19406 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19349_new#19375 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19368_alt#19393 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19414 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19421 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #remaining#19346 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19352 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19349_new#19375_alt#19406, ##D_reached#19349_new#19375, ##active#19368_alt#19393, #G_stored#19414, #G_stored#19421, #bucket#19345, #condition#19352, #delta#19333, #start#19334, D, G
eval(let
        v0 = Finch.Scalar{0, Int64}(0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{Inf, Float64}(Inf)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_6e52c32f40e84485ad89dc20bcedc571_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v0[] += 1
        v10 .= 0
        for v22 = 1:v12
            for v23 = 1:v13
                let v24 = v1[v23,v22]
                    v10[] += Finch.and((v24 >= (v2[] + (v0[] * v3[]))),!isequal(v24,Inf))
                end
            end
        end
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= (v10[] > 0)
        return v4,v5,v6,v7,v8,v0,v11,v3,v2,v1,v9
    end
end)

function kernel_6e52c32f40e84485ad89dc20bcedc571(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0, Int64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_6e52c32f40e84485ad89dc20bcedc571_scalars(glam_s_v0, v1, glam_s_v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, glam_s_v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 41
# arguments: #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19358 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19359 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_bucket#19335, #G_H#19341, #G_L#19338, #delta#19333, #init_arg#19358, #init_arg#19359, #start#19334, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{Inf, Float64}(Inf)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = 1
        v10 = 1
    Finch.@finch_kernel function kernel_6d6bff5cbb0042d994f21dc1d3918fb8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v5 .= Inf
        v6 .= Inf
        for v19 = 1:v9
            for v20 = 1:v10
                let v21 = v1[v20,v19]
                    if !isequal(ifelse(!((v0[] <= v21)),v21,Inf),Inf)
                        v5[v20,v19] <<Finch.initwrite(Inf)>>= ifelse(!((v0[] <= v21)),v21,Inf)
                    end
                    if !isequal(ifelse((v0[] <= v21),v21,Inf),Inf)
                        v6[v20,v19] <<Finch.initwrite(Inf)>>= ifelse((v0[] <= v21),v21,Inf)
                    end
                end
            end
        end
        v7[] := finch_size(v2,0)
        v8[] := finch_size(v2,1)
        return v3,v6,v5,v0,v7,v8,v4,v2
    end
end)

function kernel_6d6bff5cbb0042d994f21dc1d3918fb8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_6d6bff5cbb0042d994f21dc1d3918fb8_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 42
# arguments: #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached#19357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #remaining#19354 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19363 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19383 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19384 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_reached#19357, #G_H#19341, #G_L#19338, #bucket#19353, #condition#19363, #delta#19333, #init_arg#19383, #init_arg#19384, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_dad4400bc84d435bb33ebd67a386a381_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v7[] := 0
        v8[] := 1
        v9 .= false
        v9[] <<Finch.initwrite(false)>>= (v8[] > 0)
        v10[] := finch_size(v0,0)
        v11[] := finch_size(v0,1)
        return v1,v2,v3,v7,v9,v4,v10,v11,v5,v6
    end
end)

function kernel_dad4400bc84d435bb33ebd67a386a381(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_results = kernel_dad4400bc84d435bb33ebd67a386a381_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 43
# arguments: #D_reached#19357 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19363 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19385 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19386 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #condition#19363, #delta#19333, #init_arg#19385, #init_arg#19386, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_963f0b805f694aa4ac3ee516b7ecfd42_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_963f0b805f694aa4ac3ee516b7ecfd42(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_963f0b805f694aa4ac3ee516b7ecfd42_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 44
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19363 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19428 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19429 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#19357_new#19381, #G_H#19341, #G_L#19338, #bucket#19353, #condition#19363, #delta#19333, #init_arg#19428, #init_arg#19429, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_c336a563df3e4a70b4ef6ec61b8dc5b7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_c336a563df3e4a70b4ef6ec61b8dc5b7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_c336a563df3e4a70b4ef6ec61b8dc5b7_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 45
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19363 :: FiberTensorFType(ElementLevelFType(fv=False)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19441 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19442 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_reached#19357_new#19381, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #bucket#19353, #condition#19363, #delta#19333, #init_arg#19441, #init_arg#19442, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{Inf, Float64}(Inf)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_66b441a8d5c249aeb5977df7c04ccf2e_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v9[] := finch_size(v0,0)
        v10[] := finch_size(v0,1)
        return v0,v1,v2,v3,v4,v5,v6,v9,v10,v7,v8
    end
end)

function kernel_66b441a8d5c249aeb5977df7c04ccf2e(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v7))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_66b441a8d5c249aeb5977df7c04ccf2e_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, glam_s_v9, glam_s_v10)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v9 ? v9 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 46
# arguments: #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19382 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19370_in_dense#19430 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19370_nnz_count#19431 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_in_dense#19430, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #changed#19382, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ##active#19370_nnz_count#19431
eval(let
        v0 = Finch.Scalar{Inf, Float64}(Inf)
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{0, Int64}(0)
        v19 = 1
        v20 = 1
    Finch.@finch_kernel function kernel_17df93c4710b44b3839906eadc7b77c8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19,v20)
        v11[] := (v0[] + (v1[] * v2[]))
        v12[] := (v0[] + ((v1[] + 1) * v2[]))
        v13 .= Inf
        v18 .= 0
        v14 .= Inf
        for v35 = 1:v19
            for v36 = 1:v20
                let v37 = v3[v36,v35]
                    v13[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                    v18[] += !isequal(ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf),Inf)
                    v14[v36,v35] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v37 >= v11[]),(v37 < v12[])),v37,Inf)
                end
            end
        end
        v15[] := true
        v16[] := true
        v17[] := true
        return v4,v17,v14,v5,v6,v7,v8,v16,v9,v10,v13,v1,v15,v2,v12,v11,v0,v3,v18
    end
end)

function kernel_17df93c4710b44b3839906eadc7b77c8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, v20)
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
    glam_results = kernel_17df93c4710b44b3839906eadc7b77c8_scalars(glam_s_v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, glam_s_v16, glam_s_v17, glam_s_v18, v19, v20)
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

# block kernel 47
# arguments: ##active#19370_stored#19446 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_stored#19447 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_est#19449 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_use_dense#19445 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19445, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{0.0, Float64}(0.0)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_cdd43865f9ef4272a7038fb5bb836d59_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v18[] := (v17[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v18,v6,v4,v3,v7,v8,v9,v2,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_cdd43865f9ef4272a7038fb5bb836d59(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_cdd43865f9ef4272a7038fb5bb836d59_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v17, glam_s_v17)
    glam_scalar_store!(v18, glam_s_v18)
    return map(x -> x === glam_s_v18 ? v18 : x === glam_s_v17 ? v17 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 48
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_nnz_count#19444 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ###D_reached#19357_new#19381_nnz_count#19444
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_91393070b56f43b19cf77ca66739520a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v6,v7,v1,v0,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_91393070b56f43b19cf77ca66739520a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_91393070b56f43b19cf77ca66739520a_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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

# block kernel 49
# arguments: ###D_reached#19357_new#19381_stored#19450 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_stored#19451 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19445 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_to_sparse#19452 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_to_sparse#19452, ###D_reached#19357_new#19381_use_dense#19445, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8d3a548396744aacaf06ab413232c48b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v17[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v18 .= false
        v18[] <<Finch.initwrite(false)>>= !(v17[])
        return v3,v18,v17,v4,v2,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_8d3a548396744aacaf06ab413232c48b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_results = kernel_8d3a548396744aacaf06ab413232c48b_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17, glam_s_v18)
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

# block kernel 50
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19445 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19445, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_90fb6789613843198b52b9682524566b_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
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

function kernel_90fb6789613843198b52b9682524566b(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_90fb6789613843198b52b9682524566b_scalars(v0, glam_s_v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17)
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

# block kernel 51
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19445 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19445, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_945aea5126784a8aa1f62bad0b805daf_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_945aea5126784a8aa1f62bad0b805daf(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_945aea5126784a8aa1f62bad0b805daf_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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

# block kernel 52
# arguments: ###D_reached#19357_new#19381_use_dense#19445 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_28f7714a2d364a93b3b7012459ce60f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16)
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= v0[]
        return v1,v16,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_28f7714a2d364a93b3b7012459ce60f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_28f7714a2d364a93b3b7012459ce60f5_scalars(glam_s_v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16)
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

# block kernel 53
# arguments: ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#19370_alt#19427_stored#19454 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_est#19456 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19453, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0.0, Float64}(0.0)
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b009c49c77ee488dba19d9f83635ee1f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v16[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v17[] := (v16[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v17,v6,v4,v7,v3,v0,v8,v2,v9,v10,v11,v12,v13,v14,v15
    end
end)

function kernel_b009c49c77ee488dba19d9f83635ee1f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v16))
    glam_s_v17 = Finch.Scalar{false, Bool}(glam_scalar_value(v17))
    glam_results = kernel_b009c49c77ee488dba19d9f83635ee1f_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, glam_s_v17)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v17, glam_s_v17)
    return map(x -> x === glam_s_v17 ? v17 : x === glam_s_v16 ? v16 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 54
# arguments: ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_nnz_count#19444 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ###D_reached#19357_new#19381_nnz_count#19444
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_9c11b03dfa664b16b0cd3aadb9b34fa1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
        v14 .= Inf
        for v32 = 1:v16
            for v33 = 1:v17
                let v34 = v0[v33,v32]
                    if !isequal(v34,Inf)
                        for v35 = 1:v19
                            v14[v35,v32] <<min>>= (v34 + v1[v35,v33])
                        end
                    end
                end
            end
        end
        v15 .= 0
        for v36 = 1:v16
            for v37 = 1:v19
                v15[] += !isequal(v14[v37,v36],Inf)
            end
        end
        return v2,v3,v14,v4,v5,v0,v6,v1,v7,v8,v9,v10,v11,v12,v13,v15
    end
end)

function kernel_9c11b03dfa664b16b0cd3aadb9b34fa1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_results = kernel_9c11b03dfa664b16b0cd3aadb9b34fa1_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, v14, glam_s_v15, v16, v17, v19)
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

# block kernel 55
# arguments: ###D_reached#19357_new#19381_stored#19457 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_stored#19458 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_to_sparse#19459 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_to_sparse#19459, ###D_reached#19357_new#19381_use_dense#19453, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_8d3a548396744aacaf06ab413232c48b

# block kernel 56
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19453, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_90fb6789613843198b52b9682524566b

# block kernel 57
# arguments: ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_use_dense#19453, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v16 = 1
        v17 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_ecf49b77e815473e9f8f5672ff72e118_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v19)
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

function kernel_ecf49b77e815473e9f8f5672ff72e118(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v19)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v13))
    glam_results = kernel_ecf49b77e815473e9f8f5672ff72e118_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, v15, v16, v17, v19)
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

# block kernel 58
# arguments: ###D_reached#19357_new#19381_use_dense#19453 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_28f7714a2d364a93b3b7012459ce60f5

# block kernel 59
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_de3eb2b5e94d4fcf9064d36e26cc92d6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_de3eb2b5e94d4fcf9064d36e26cc92d6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_de3eb2b5e94d4fcf9064d36e26cc92d6_scalars(v0, v1, v2, glam_s_v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 60
# arguments: ###D_reached#19357_new#19381_stored#19433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_stored#19434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_est#19435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Scalar{0.0, Float64}(0.0)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_041eeb5b5fb641ecad555cbadcd61cfc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := min((v0[] * v1[]),(finch_size(v2,0) * finch_size(v2,1)))
        v19[] := (v18[] > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        return v3,v4,v5,v6,v7,v8,v9,v19,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_041eeb5b5fb641ecad555cbadcd61cfc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_041eeb5b5fb641ecad555cbadcd61cfc_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 61
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_nnz_count#19431 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ##active#19370_nnz_count#19431
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_17bcb6ecafb84cae83dd2df6fea4395a_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_17bcb6ecafb84cae83dd2df6fea4395a(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_17bcb6ecafb84cae83dd2df6fea4395a_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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

# block kernel 62
# arguments: ##active#19370_stored#19436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_stored#19437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19370_to_sparse#19438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_to_sparse#19438, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v18 = Finch.Scalar{false, Bool}(false)
        v19 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_539f33ee364a418cb38917e4cbb394a1_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v18[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v19 .= false
        v19[] <<Finch.initwrite(false)>>= !(v18[])
        return v3,v4,v5,v6,v7,v8,v9,v19,v18,v10,v11,v2,v12,v13,v14,v15,v16,v17
    end
end)

function kernel_539f33ee364a418cb38917e4cbb394a1(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v16))
    glam_s_v18 = Finch.Scalar{false, Bool}(glam_scalar_value(v18))
    glam_s_v19 = Finch.Scalar{false, Bool}(glam_scalar_value(v19))
    glam_results = kernel_539f33ee364a418cb38917e4cbb394a1_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, glam_s_v16, v17, glam_s_v18, glam_s_v19)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    glam_scalar_store!(v16, glam_s_v16)
    glam_scalar_store!(v18, glam_s_v18)
    glam_scalar_store!(v19, glam_s_v19)
    return map(x -> x === glam_s_v19 ? v19 : x === glam_s_v18 ? v18 : x === glam_s_v16 ? v16 : x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 63
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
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
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_38e5b3b952554fbba241c6dbbc9b7d76_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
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

function kernel_38e5b3b952554fbba241c6dbbc9b7d76(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_results = kernel_38e5b3b952554fbba241c6dbbc9b7d76_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, v16, v17, v18)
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

# block kernel 64
# arguments: ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_35d6f8360a7b487db896c0e20e668b16_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v5,v6,v1,v0,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_35d6f8360a7b487db896c0e20e668b16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_35d6f8360a7b487db896c0e20e668b16_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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

# block kernel 65
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = 1
        v17 = 1
    Finch.@finch_kernel function kernel_57fc85a303b845e3bae3b8bcafcc4bc8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        for v32 = 1:v16
            for v33 = 1:v17
                v0[v33,v32] <<min>>= v1[v33,v32]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v0
    end
end)

function kernel_57fc85a303b845e3bae3b8bcafcc4bc8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v11 = Finch.Scalar{0, Int64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_57fc85a303b845e3bae3b8bcafcc4bc8_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17)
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

# block kernel 66
# arguments: ###D_reached#19357_new#19381_stored#19433 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_stored#19434 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_est#19435 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_041eeb5b5fb641ecad555cbadcd61cfc

# block kernel 67
# arguments: ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_nnz_count#19431 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ##active#19370_nnz_count#19431
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0, Int64}(0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{Inf, Float64}(Inf)
        v15 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v16 = Finch.Scalar{0, Int64}(0)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_0219a65c2ddc4ccd8137b28e9c2fbc14_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v15 .= Inf
        v16 .= 0
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            v15[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            v16[] += !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v9,v10,v11,v15,v12,v13,v4,v3,v14,v2,v16
    end
end)

function kernel_0219a65c2ddc4ccd8137b28e9c2fbc14(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v12 = Finch.Scalar{0, Int64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v14))
    glam_s_v16 = Finch.Scalar{0, Int64}(glam_scalar_value(v16))
    glam_results = kernel_0219a65c2ddc4ccd8137b28e9c2fbc14_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, v11, glam_s_v12, glam_s_v13, glam_s_v14, v15, glam_s_v16, v17, v18)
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

# block kernel 68
# arguments: ##active#19370_stored#19436 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_stored#19437 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19370_to_sparse#19438 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_to_sparse#19438, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_539f33ee364a418cb38917e4cbb394a1

# block kernel 69
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
# reuses kernel_38e5b3b952554fbba241c6dbbc9b7d76

# block kernel 70
# arguments: ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{false, Bool}(false)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_7b20a4caf8254089b93b4c2cf7e27fb8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v16 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v2[v34,v33]
                    let v36 = v1[v34,v33]
                        let v37 = v0[v34,v33]
                            if !isequal(ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf),Inf)
                                v16[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v37,Inf),!isequal(v36,ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf))),ifelse(Finch.and((v35 >= v3[]),(v35 < v4[])),v35,Inf),Inf)
                            end
                        end
                    end
                end
            end
        end
        return v0,v5,v1,v6,v7,v8,v16,v9,v10,v11,v12,v13,v14,v4,v3,v15,v2
    end
end)

function kernel_7b20a4caf8254089b93b4c2cf7e27fb8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v15))
    glam_results = kernel_7b20a4caf8254089b93b4c2cf7e27fb8_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, glam_s_v9, v10, v11, v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, v17, v18)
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

# block kernel 71
# arguments: ##active#19370_use_dense#19432 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_in_dense#19430 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_in_dense#19430, ##active#19370_use_dense#19432, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0, Int64}(0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{0.0, Float64}(0.0)
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{Inf, Float64}(Inf)
        v16 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v17 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_87cfefab9b81426ab92b0d7aa9f5e0fb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17)
        v17 .= false
        v17[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v4,v5,v6,v7,v17,v0,v8,v9,v10,v11,v12,v13,v14,v15,v16
    end
end)

function kernel_87cfefab9b81426ab92b0d7aa9f5e0fb(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17)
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
    glam_results = kernel_87cfefab9b81426ab92b0d7aa9f5e0fb_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, glam_s_v11, glam_s_v12, glam_s_v13, glam_s_v14, glam_s_v15, v16, glam_s_v17)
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

# block kernel 72
# arguments: #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_in_dense#19430 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19382 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_in_dense#19430, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #changed#19382, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_a76ae78d307c4c7a912056b351133d91_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v10,v11,v12,v13,v0,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_a76ae78d307c4c7a912056b351133d91(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_a76ae78d307c4c7a912056b351133d91_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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

# block kernel 73
# arguments: ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_bucket#19335_prev#19369 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_in_dense#19430 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19370 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #changed#19382 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_bucket#19335_prev#19369, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_in_dense#19430, #G_H#19341, #G_L#19338, #active#19370, #bucket#19353, #changed#19382, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{0, Int64}(0)
        v15 = Finch.Scalar{0.0, Float64}(0.0)
        v16 = Finch.Scalar{Inf, Float64}(Inf)
        v17 = Finch.Scalar{false, Bool}(false)
        v18 = 1
        v19 = 1
    Finch.@finch_kernel function kernel_c97bf9020e744c5cadafe2f92360fb90_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18,v19)
        v17 .= false
        for v34 = 1:v18
            for v35 = 1:v19
                let v36 = v1[v35,v34]
                    let v37 = v0[v35,v34]
                        if !isequal(v37,Inf)
                            v4[v35,v34] := ifelse(Finch.and((v36 >= v2[]),(v36 < v3[])),v36,Inf)
                        end
                        v17[] |= !isequal(v37,Inf)
                    end
                end
            end
        end
        return v5,v6,v4,v7,v8,v9,v0,v10,v11,v12,v13,v14,v17,v15,v3,v2,v16,v1
    end
end)

function kernel_c97bf9020e744c5cadafe2f92360fb90(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19)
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
    glam_results = kernel_c97bf9020e744c5cadafe2f92360fb90_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, v13, glam_s_v14, glam_s_v15, glam_s_v16, glam_s_v17, v18, v19)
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

# block kernel 74
# arguments: ##active#19370_in_dense#19430 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19370_in_alt#19439 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_dense#19443, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, ##active#19370_in_alt#19439, #G_H#19341, #G_L#19338, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{Inf, Float64}(Inf)
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_555912adcdd4490db58119803eb3b897_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v15 .= false
        v15[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v2,v3,v4,v5,v6,v15,v7,v8,v9,v10,v11,v12,v13,v14
    end
end)

function kernel_555912adcdd4490db58119803eb3b897(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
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
    glam_results = kernel_555912adcdd4490db58119803eb3b897_scalars(glam_s_v0, v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, glam_s_v13, v14, glam_s_v15)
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

# block kernel 75
# arguments: ###D_reached#19357_new#19381_in_dense#19443 :: FiberTensorFType(ElementLevelFType(fv=False)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_in_alt#19460 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ###D_reached#19357_new#19381_in_alt#19460, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{Inf, Float64}(Inf)
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b678a406bbdb4f7e801e7ca26452d1ae_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14)
        v14 .= false
        v14[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v14,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13
    end
end)

function kernel_b678a406bbdb4f7e801e7ca26452d1ae(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v12))
    glam_s_v14 = Finch.Scalar{false, Bool}(glam_scalar_value(v14))
    glam_results = kernel_b678a406bbdb4f7e801e7ca26452d1ae_scalars(glam_s_v0, v1, v2, glam_s_v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, glam_s_v10, glam_s_v11, glam_s_v12, v13, glam_s_v14)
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

# block kernel 76
# arguments: ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ###D_reached#19357_new#19381_nnz_count#19444 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ###D_reached#19357_new#19381_alt#19440, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #bucket#19353, #delta#19333, #hi#19356, #lo#19355, #start#19334, D, ###D_reached#19357_new#19381_nnz_count#19444
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{Inf, Float64}(Inf)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Scalar{0, Int64}(0)
        v14 = 1
        v15 = 1
    Finch.@finch_kernel function kernel_4db52f4b37c843e7a71e6305e6bbe966_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v12 .= Inf
        v13 .= 0
        for v26 = 1:v14
            for v27 = 1:v15
                let v28 = v0[v27,v26]
                    v12[v27,v26] <<Finch.initwrite(Inf)>>= v28
                    v13[] += !isequal(v28,Inf)
                end
            end
        end
        return v0,v12,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13
    end
end)

function kernel_4db52f4b37c843e7a71e6305e6bbe966(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v10))
    glam_s_v13 = Finch.Scalar{0, Int64}(glam_scalar_value(v13))
    glam_results = kernel_4db52f4b37c843e7a71e6305e6bbe966_scalars(v0, glam_s_v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, glam_s_v8, glam_s_v9, glam_s_v10, v11, v12, glam_s_v13, v14, v15)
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

# block kernel 77
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #lo#19355 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #hi#19356 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_H#19341 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #bucket#19353 :: FiberTensorFType(ElementLevelFType(fv=0)), #start#19334 :: FiberTensorFType(ElementLevelFType(fv=inf)), #delta#19333 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ###D_reached#19357_new#19381_alt#19440 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_reached#19357_new#19381 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##G_L#19338_stored#19448 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##G_L#19338_stored#19455 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19370_alt#19427 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_L#19338 :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #D_bucket#19335 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_reached_heavy#19360 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #remaining#19354 :: FiberTensorFType(ElementLevelFType(fv=0)), #condition#19363 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ###D_reached#19357_new#19381_alt#19440, ##D_reached#19357_new#19381, ##G_L#19338_stored#19448, ##G_L#19338_stored#19455, ##active#19370_alt#19427, #G_H#19341, #G_L#19338, #bucket#19353, #condition#19363, #delta#19333, #start#19334, D
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{0, Int64}(0)
        v5 = Finch.Scalar{Inf, Float64}(Inf)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v14 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v15 = Finch.Scalar{0, Int64}(0)
        v16 = Finch.Scalar{false, Bool}(false)
        v17 = 1
        v18 = 1
    Finch.@finch_kernel function kernel_37d10c55021c4cd1a42595c5755043ac_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15,v16,v17,v18)
        v13 .= Inf
        for v33 = 1:v17
            for v34 = 1:v18
                let v35 = v0[v34,v33]
                    v13[v34,v33] <<Finch.initwrite(Inf)>>= ifelse(Finch.and((v35 >= v1[]),(v35 < v2[])),v35,Inf)
                end
            end
        end
        v14 .= Inf
        for v36 = 1:v17
            for v37 = 1:v18
                let v38 = v13[v37,v36]
                    if !isequal(v38,Inf)
                        for v39 = 1:v18
                            let v40 = v3[v39,v37]
                                if !isequal((v38 + v40),Inf)
                                    v14[v39,v36] <<min>>= (v38 + v40)
                                end
                            end
                        end
                    end
                end
            end
        end
        for v41 = 1:v17
            for v42 = 1:v18
                v0[v42,v41] <<min>>= v14[v42,v41]
            end
        end
        v4[] += 1
        v15 .= 0
        for v43 = 1:v17
            for v44 = 1:v18
                let v45 = v0[v44,v43]
                    v15[] += Finch.and((v45 >= (v5[] + (v4[] * v6[]))),!isequal(v45,Inf))
                end
            end
        end
        v16 .= false
        v16[] <<Finch.initwrite(false)>>= (v15[] > 0)
        return v7,v8,v9,v10,v11,v3,v12,v4,v16,v6,v5,v0
    end
end)

function kernel_37d10c55021c4cd1a42595c5755043ac(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v4 = Finch.Scalar{0, Int64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{Inf, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v15 = Finch.Scalar{0, Int64}(glam_scalar_value(v15))
    glam_s_v16 = Finch.Scalar{false, Bool}(glam_scalar_value(v16))
    glam_results = kernel_37d10c55021c4cd1a42595c5755043ac_scalars(v0, glam_s_v1, glam_s_v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, glam_s_v10, v11, v12, v13, v14, glam_s_v15, glam_s_v16, v17, v18)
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

# block kernel 78
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D_new :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #init_arg#19391 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19392 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#19374_nnz_count#19465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#19373, #active#19374, #init_arg#19391, #init_arg#19392, D, G, ##active#19374_nnz_count#19465
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0, Int64}(0)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
        v9 = 1
    Finch.@finch_kernel function kernel_fe2d67c2629a4e5bb1b3cb72231eaf71_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v3 .= Inf
        v7 .= 0
        v4 .= Inf
        for v18 = 1:v8
            for v19 = 1:v9
                let v20 = v0[v19,v18]
                    v3[v19,v18] <<Finch.initwrite(Inf)>>= v20
                    v7[] += !isequal(v20,Inf)
                    v4[v19,v18] <<Finch.initwrite(Inf)>>= v20
                end
            end
        end
        v5[] := finch_size(v1,0)
        v6[] := finch_size(v1,1)
        return v4,v3,v5,v6,v0,v2,v7
    end
end)

function kernel_fe2d67c2629a4e5bb1b3cb72231eaf71(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v5 = Finch.Scalar{0, Int64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_fe2d67c2629a4e5bb1b3cb72231eaf71_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 79
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19388 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19462 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19463 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#19387, #D_prev#19373, #active#19374, #changed#19388, #init_arg#19462, #init_arg#19463, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_05ebf63f9684421fa3ddefde6159dc29_scalars(v0,v1,v2,v3,v4,v5,v6,v7)
        v5[] := true
        v6[] := finch_size(v0,0)
        v7[] := finch_size(v0,1)
        return v1,v2,v0,v5,v6,v7,v3,v4
    end
end)

function kernel_05ebf63f9684421fa3ddefde6159dc29(v0, v1, v2, v3, v4, v5, v6, v7)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_05ebf63f9684421fa3ddefde6159dc29_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, glam_s_v7)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 80
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19388 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#19477 :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#19478 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#19374_alt#19461, ##active#19374_in_dense#19464, #D_new_new#19387, #D_prev#19373, #active#19374, #changed#19388, #init_arg#19477, #init_arg#19478, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
        v9 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d95ff51accd5406dadcf186093459c85_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v7[] := true
        v8[] := finch_size(v0,0)
        v9[] := finch_size(v0,1)
        return v1,v7,v0,v2,v3,v4,v8,v9,v5,v6
    end
end)

function kernel_d95ff51accd5406dadcf186093459c85(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_d95ff51accd5406dadcf186093459c85_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8, glam_s_v9)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 81
# arguments: ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #changed#19388 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_in_dense#19464, #D_new_new#19387, #D_prev#19373, #active#19374, #changed#19388, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_b4de3f44b8c24229b0ba2f051f3e49ad_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_b4de3f44b8c24229b0ba2f051f3e49ad(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_b4de3f44b8c24229b0ba2f051f3e49ad_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 82
# arguments: ##active#19374_stored#19482 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_stored#19483 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_est#19485 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_use_dense#19481 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19481, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_8e63b393551443d7bb83391a39db8884_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := min(((max(v0[],1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v12[] := (v11[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v12,v6,v4,v7,v3,v8,v9,v10,v2
    end
end)

function kernel_8e63b393551443d7bb83391a39db8884(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_8e63b393551443d7bb83391a39db8884_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 83
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_nnz_count#19480 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19387_alt#19476, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G, ##D_new_new#19387_nnz_count#19480
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_983647fac5124e0d9982aaa187eddfd7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v3,v8,v4,v5,v6,v0,v7,v1,v9
    end
end)

function kernel_983647fac5124e0d9982aaa187eddfd7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_983647fac5124e0d9982aaa187eddfd7_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 84
# arguments: ##D_new_new#19387_stored#19486 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19487 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19481 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_to_sparse#19488 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_to_sparse#19488, ##D_new_new#19387_use_dense#19481, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ddce00764771428c879ea0bd6fae4a92_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v3,v12,v11,v4,v2,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_ddce00764771428c879ea0bd6fae4a92(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_ddce00764771428c879ea0bd6fae4a92_scalars(glam_s_v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 85
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19481 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19481, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_cfc68a4b1fdd4b5c9a3542d1b531484c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10, v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 86
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19481 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19481, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_ff4a5a63f2a24bbd826e586c12a9182d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_ff4a5a63f2a24bbd826e586c12a9182d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_ff4a5a63f2a24bbd826e586c12a9182d_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 87
# arguments: ##D_new_new#19387_use_dense#19481 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_773c82f5cf264bc4ba998867056dc0fc_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_773c82f5cf264bc4ba998867056dc0fc(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_773c82f5cf264bc4ba998867056dc0fc_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 88
# arguments: ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ###active#19374_alt#19461_stored#19490 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_est#19492 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_7f62267e304842cca1b4df90657a79f2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min(((max(finch_size(v0,0),1) * max(min(v1[],finch_size(v2,0)),1)) * max(v3[],1)),(finch_size(v4,0) * finch_size(v4,1)))
        v11[] := (v10[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v11,v0,v4,v6,v7,v3,v8,v9,v2
    end
end)

function kernel_7f62267e304842cca1b4df90657a79f2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7f62267e304842cca1b4df90657a79f2_scalars(v0, glam_s_v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 89
# arguments: ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_nnz_count#19480 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19387_alt#19476, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G, ##D_new_new#19387_nnz_count#19480
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Scalar{0.0, Float64}(0.0)
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Scalar{0, Int64}(0)
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_77008f9fa9b145ed9996776b5d78bd2f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
        v8 .= Inf
        for v24 = 1:v10
            for v25 = 1:v11
                let v26 = v0[v25,v24]
                    if !isequal(v26,Inf)
                        for v27 = 1:v13
                            v8[v27,v24] <<min>>= (v26 + v1[v27,v25])
                        end
                    end
                end
            end
        end
        v9 .= 0
        for v28 = 1:v10
            for v29 = 1:v13
                v9[] += !isequal(v8[v29,v28],Inf)
            end
        end
        return v2,v0,v8,v3,v4,v5,v6,v7,v1,v9
    end
end)

function kernel_77008f9fa9b145ed9996776b5d78bd2f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_77008f9fa9b145ed9996776b5d78bd2f_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v11, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 90
# arguments: ##D_new_new#19387_stored#19493 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19494 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_to_sparse#19495 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_to_sparse#19495, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_ddce00764771428c879ea0bd6fae4a92

# block kernel 91
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_cfc68a4b1fdd4b5c9a3542d1b531484c

# block kernel 92
# arguments: ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_use_dense#19489, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_f01ac1e2223449ef928e0297de5267c2_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v13)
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

function kernel_f01ac1e2223449ef928e0297de5267c2(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v13)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_f01ac1e2223449ef928e0297de5267c2_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v11, v13)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 93
# arguments: ##D_new_new#19387_use_dense#19489 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_773c82f5cf264bc4ba998867056dc0fc

# block kernel 94
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_4937a05ba3214b67a3888a9b50d7d294_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_4937a05ba3214b67a3888a9b50d7d294(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_4937a05ba3214b67a3888a9b50d7d294_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 95
# arguments: #D_stored#19467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_est#19471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Scalar{0.0, Float64}(0.0)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{0.0, Float64}(0.0)
        v12 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v13 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v14 = Finch.Scalar{0.0, Float64}(0.0)
        v15 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_01de7fe6dfeb4ee2babaf799051ee52d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13,v14,v15)
        v14[] := min(min((v0[] * v1[]),(v2[] * v3[])),(finch_size(v4,0) * finch_size(v4,1)))
        v15[] := (v14[] > (0.04 * (finch_size(v4,0) * finch_size(v4,1))))
        return v5,v6,v7,v15,v8,v9,v10,v11,v4,v12,v13
    end
end)

function kernel_01de7fe6dfeb4ee2babaf799051ee52d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v11))
    glam_s_v14 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v14))
    glam_s_v15 = Finch.Scalar{false, Bool}(glam_scalar_value(v15))
    glam_results = kernel_01de7fe6dfeb4ee2babaf799051ee52d_scalars(glam_s_v0, glam_s_v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11, v12, v13, glam_s_v14, glam_s_v15)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v14, glam_s_v14)
    glam_scalar_store!(v15, glam_s_v15)
    return map(x -> x === glam_s_v15 ? v15 : x === glam_s_v14 ? v14 : x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 96
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_nnz_count#19465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G, ##active#19374_nnz_count#19465
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e5846de359de45d68261b6812536d79d_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v3,v4,v5,v0,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_e5846de359de45d68261b6812536d79d(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_e5846de359de45d68261b6812536d79d_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 97
# arguments: ##active#19374_stored#19472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_stored#19473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_to_sparse#19474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_to_sparse#19474, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{false, Bool}(false)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_566fba6f2f1e4c39ada56fd794d3916c_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := ((v0[] * v1[]) > (0.04 * (finch_size(v2,0) * finch_size(v2,1))))
        v13 .= false
        v13[] <<Finch.initwrite(false)>>= !(v12[])
        return v3,v4,v5,v13,v12,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_566fba6f2f1e4c39ada56fd794d3916c(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_566fba6f2f1e4c39ada56fd794d3916c_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 98
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_e41271da09b04a009093618636e9b96f_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_e41271da09b04a009093618636e9b96f(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e41271da09b04a009093618636e9b96f_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 99
# arguments: #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_0b2c6e07a06b43c39b03f46fe1def3d3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_0b2c6e07a06b43c39b03f46fe1def3d3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_0b2c6e07a06b43c39b03f46fe1def3d3_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 100
# arguments: D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = 1
        v11 = 1
    Finch.@finch_kernel function kernel_e9a82d73dea14c65986f95be596d7261_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        for v24 = 1:v10
            for v25 = 1:v11
                v0[v25,v24] <<min>>= v1[v25,v24]
            end
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_e9a82d73dea14c65986f95be596d7261(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_e9a82d73dea14c65986f95be596d7261_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 101
# arguments: #D_stored#19467 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_stored#19468 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19469 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#19387_stored#19470 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_est#19471 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_01de7fe6dfeb4ee2babaf799051ee52d

# block kernel 102
# arguments: ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_nnz_count#19465 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G, ##active#19374_nnz_count#19465
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Scalar{0, Int64}(0)
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_ba5d0ecd2e854517946b07609fe10840_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v9 .= Inf
        v10 .= 0
        for v25 = 1:v11
            for v26 = 1:v12
                let v27 = v2[v26,v25]
                    let v28 = v1[v26,v25]
                        let v29 = v0[v26,v25]
                            v9[v26,v25] <<Finch.initwrite(Inf)>>= ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf)
                            v10[] += !isequal(ifelse(Finch.and(!isequal(v29,Inf),!isequal(v28,v27)),v27,Inf),Inf)
                        end
                    end
                end
            end
        end
        return v0,v3,v4,v5,v1,v6,v7,v9,v2,v8,v10
    end
end)

function kernel_ba5d0ecd2e854517946b07609fe10840(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_ba5d0ecd2e854517946b07609fe10840_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 103
# arguments: ##active#19374_stored#19472 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#19374_stored#19473 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_to_sparse#19474 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_to_sparse#19474, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_566fba6f2f1e4c39ada56fd794d3916c

# block kernel 104
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
# reuses kernel_e41271da09b04a009093618636e9b96f

# block kernel 105
# arguments: ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v11 = 1
        v12 = 1
    Finch.@finch_kernel function kernel_a8f11750adf14401bd26fa14887302f5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_a8f11750adf14401bd26fa14887302f5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_a8f11750adf14401bd26fa14887302f5_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11, v12)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 106
# arguments: ##active#19374_use_dense#19466 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_in_dense#19464, ##active#19374_use_dense#19466, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, D, G
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{false, Bool}(false)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_69d9e05049b345d0aa182baf656374a8_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_69d9e05049b345d0aa182baf656374a8(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_69d9e05049b345d0aa182baf656374a8_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 107
# arguments: #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_in_dense#19464, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, #changed#19388, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v6 = Finch.Scalar{false, Bool}(false)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_60d664108efd432485c5f1f6eb092dbd_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v5,v6,v7,v2,v8,v9,v0,v11,v1,v10
    end
end)

function kernel_60d664108efd432485c5f1f6eb092dbd(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_60d664108efd432485c5f1f6eb092dbd_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 108
# arguments: ##active#19374_alt#19461 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #D_prev#19373 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_alt#19476 :: FiberTensorFType(DenseLevelFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#19387 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), #G_stored#19484 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#19491 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#19374 :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#19388 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_alt#19476, ##D_new_new#19387_in_dense#19479, ##active#19374_alt#19461, ##active#19374_in_dense#19464, #D_new_new#19387, #D_prev#19373, #G_stored#19484, #G_stored#19491, #active#19374, #changed#19388, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = 1
        v13 = 1
    Finch.@finch_kernel function kernel_4ccb022b0b6f49c7928cd93eae302839_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v11 .= false
        for v26 = 1:v12
            for v27 = 1:v13
                let v28 = v0[v27,v26]
                    if !isequal(v28,Inf)
                        v2[v27,v26] := v1[v27,v26]
                    end
                    v11[] |= !isequal(v28,Inf)
                end
            end
        end
        return v3,v4,v0,v5,v6,v2,v7,v8,v9,v11,v1,v10
    end
end)

function kernel_4ccb022b0b6f49c7928cd93eae302839(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_4ccb022b0b6f49c7928cd93eae302839_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12, v13)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 109
# arguments: ##active#19374_in_dense#19464 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##active#19374_in_alt#19475 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_in_dense#19479, ##active#19374_in_alt#19475, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_e70d128c96a24ee8bb9574ba3b388027_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_e70d128c96a24ee8bb9574ba3b388027(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_e70d128c96a24ee8bb9574ba3b388027_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 110
# arguments: ##D_new_new#19387_in_dense#19479 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(DenseLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#19387_in_alt#19496 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#19387_in_alt#19496, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ab4f6986d5ef4ab3aafb460db7d37784_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_ab4f6986d5ef4ab3aafb460db7d37784(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_ab4f6986d5ef4ab3aafb460db7d37784_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1 * d2)), d2), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1, 1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(true, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5()))
glam_alloc_6() = Finch.Tensor(Finch.ElementLevel(Inf, Vector{Float64}(undef, 1)))
const GLAM_POOL_6 = glam_pool(typeof(glam_alloc_6()))
glam_alloc_7(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1 * d2)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), zeros(Bool, d1 * d2), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_7 = glam_pool(typeof(glam_alloc_7(1, 1)))
glam_alloc_8(d1, d2) = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), 0)), d2, Finch.PlusOneVector(zeros(Int64, d1 + 1)), Finch.PlusOneVector(Int64[])), d1))
const GLAM_POOL_8 = glam_pool(typeof(glam_alloc_8(1, 1)))

function multi_source_sssp(G, S)
    local _init_arg_19331, _init_arg_19332, D_new, D, _ok_19365, _condition_19366, _delta_19333, _start_19334, _init_arg_19336, _init_arg_19337, _D_bucket_19335, _ok_19344, _condition_19364, _init_arg_19350, _init_arg_19351, _D_reached_19349, _bucket_19345, _remaining_19346, _condition_19352, _init_arg_19377, _init_arg_19378, _active_19368, __active_19368_nnz_count_19397, _init_arg_19379, _init_arg_19380, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, _init_arg_19394, _init_arg_19395, __active_19368_alt_19393, _init_arg_19407, _init_arg_19408, ___D_reached_19349_new_19375_alt_19406, _G_stored_19414, _G_stored_19421, _lo_19347, _hi_19348, __D_bucket_19335_prev_19367, _changed_19376, __active_19368_in_dense_19396, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_stored_19412, __active_19368_stored_19413, ___D_reached_19349_new_19375_est_19415, ___D_reached_19349_new_19375_use_dense_19411, ___D_reached_19349_new_19375_stored_19416, ___D_reached_19349_new_19375_stored_19417, ___D_reached_19349_new_19375_to_sparse_19418, ___active_19368_alt_19393_stored_19420, ___D_reached_19349_new_19375_est_19422, ___D_reached_19349_new_19375_use_dense_19419, ___D_reached_19349_new_19375_stored_19423, ___D_reached_19349_new_19375_stored_19424, ___D_reached_19349_new_19375_to_sparse_19425, ___D_reached_19349_new_19375_stored_19399, ___D_reached_19349_new_19375_stored_19400, __active_19368_est_19401, __active_19368_use_dense_19398, __active_19368_stored_19402, __active_19368_stored_19403, __active_19368_to_sparse_19404, __active_19368_in_alt_19405, ___D_reached_19349_new_19375_in_alt_19426, _G_L_19338, _G_H_19341, _init_arg_19358, _init_arg_19359, _D_reached_19357, _bucket_19353, _remaining_19354, _condition_19363, _init_arg_19383, _init_arg_19384, _active_19370, __active_19370_nnz_count_19431, _init_arg_19385, _init_arg_19386, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, _init_arg_19428, _init_arg_19429, __active_19370_alt_19427, _init_arg_19441, _init_arg_19442, ___D_reached_19357_new_19381_alt_19440, __G_L_19338_stored_19448, __G_L_19338_stored_19455, _lo_19355, _hi_19356, __D_bucket_19335_prev_19369, _changed_19382, __active_19370_in_dense_19430, ___D_reached_19357_new_19381_in_dense_19443, __active_19370_stored_19446, __active_19370_stored_19447, ___D_reached_19357_new_19381_est_19449, ___D_reached_19357_new_19381_use_dense_19445, ___D_reached_19357_new_19381_stored_19450, ___D_reached_19357_new_19381_stored_19451, ___D_reached_19357_new_19381_to_sparse_19452, ___active_19370_alt_19427_stored_19454, ___D_reached_19357_new_19381_est_19456, ___D_reached_19357_new_19381_use_dense_19453, ___D_reached_19357_new_19381_stored_19457, ___D_reached_19357_new_19381_stored_19458, ___D_reached_19357_new_19381_to_sparse_19459, ___D_reached_19357_new_19381_stored_19433, ___D_reached_19357_new_19381_stored_19434, __active_19370_est_19435, __active_19370_use_dense_19432, __active_19370_stored_19436, __active_19370_stored_19437, __active_19370_to_sparse_19438, __active_19370_in_alt_19439, ___D_reached_19357_new_19381_in_alt_19460, _D_reached_heavy_19360, _active_19374, _D_prev_19373, _init_arg_19391, _init_arg_19392, __active_19374_nnz_count_19465, _D_new_new_19387, __D_new_new_19387_nnz_count_19480, _changed_19388, _init_arg_19462, _init_arg_19463, __active_19374_alt_19461, __active_19374_in_dense_19464, _init_arg_19477, _init_arg_19478, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, _G_stored_19484, _G_stored_19491, __active_19374_stored_19482, __active_19374_stored_19483, __D_new_new_19387_est_19485, __D_new_new_19387_use_dense_19481, __D_new_new_19387_stored_19486, __D_new_new_19387_stored_19487, __D_new_new_19387_to_sparse_19488, ___active_19374_alt_19461_stored_19490, __D_new_new_19387_est_19492, __D_new_new_19387_use_dense_19489, __D_new_new_19387_stored_19493, __D_new_new_19387_stored_19494, __D_new_new_19387_to_sparse_19495, _D_stored_19467, _D_stored_19468, __D_new_new_19387_stored_19469, __D_new_new_19387_stored_19470, __active_19374_est_19471, __active_19374_use_dense_19466, __active_19374_stored_19472, __active_19374_stored_19473, __active_19374_to_sparse_19474, __active_19374_in_alt_19475, __D_new_new_19387_in_alt_19496
    glam_args = (G, S, )
    _init_arg_19331 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    _init_arg_19332 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_19331, _init_arg_19332, G, S, ) = kernel_9e3232848bbc408991786edee3b2867a(S, G, _init_arg_19331, _init_arg_19332)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19331[]) * Int(_init_arg_19332[]))), Int(_init_arg_19332[])), Int(_init_arg_19331[])))
    _init_arg_19331 = glam_release!(_init_arg_19331, glam_args)
    _init_arg_19332 = glam_release!(_init_arg_19332, glam_args)
    D = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(S, 0), finch_size(S, 1), ))
    _ok_19365 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _condition_19366 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
    (_condition_19366, D, D_new, G, ) = kernel_1870b3da6a0e4e6b909bed74c5ea4a09(S, G, D_new, D, _ok_19365, _condition_19366, finch_size(S, 0), finch_size(S, 1), finch_size(G, 0), finch_size(G, 1))
    _ok_19365 = glam_release!(_ok_19365, glam_args)
    if _condition_19366[]
        _condition_19366 = glam_release!(_condition_19366, glam_args)
        _delta_19333 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
        _start_19334 = glam_acquire(glam_alloc_6, GLAM_POOL_6, ())
        _init_arg_19336 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19337 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_delta_19333, _init_arg_19336, _init_arg_19337, _start_19334, D, G, ) = kernel_c095e773a997422aad45d4f0acbaba95(D, G, _delta_19333, _start_19334, _init_arg_19336, _init_arg_19337, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_bucket_19335 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19336[]) * Int(_init_arg_19337[]))), Int(_init_arg_19337[])), Int(_init_arg_19336[])))
        _init_arg_19336 = glam_release!(_init_arg_19336, glam_args)
        _init_arg_19337 = glam_release!(_init_arg_19337, glam_args)
        _ok_19344 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        _condition_19364 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (_D_bucket_19335, _condition_19364, _delta_19333, _start_19334, D, G, ) = kernel_94b8416588fe464daa6ff51da9808c87(G, _delta_19333, _D_bucket_19335, _start_19334, D, _ok_19344, _condition_19364, finch_size(G, 0), finch_size(G, 1))
        _ok_19344 = glam_release!(_ok_19344, glam_args)
        if _condition_19364[]
            _condition_19364 = glam_release!(_condition_19364, glam_args)
            _init_arg_19350 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19351 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_19335, _delta_19333, _init_arg_19350, _init_arg_19351, _start_19334, D, G, ) = kernel_628ebe95649e468b8c729de34456cb7b(D, _D_bucket_19335, _delta_19333, _start_19334, G, _init_arg_19350, _init_arg_19351)
            _D_reached_19349 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19350[]) * Int(_init_arg_19351[]))), Int(_init_arg_19351[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19350[]) + 1)), zeros(Bool, Int(_init_arg_19350[]) * Int(_init_arg_19351[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19350[])))
            _init_arg_19350 = glam_release!(_init_arg_19350, glam_args)
            _init_arg_19351 = glam_release!(_init_arg_19351, glam_args)
            _bucket_19345 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_19346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_19352 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_19377 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19378 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_19349, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19377, _init_arg_19378, _start_19334, D, G, ) = kernel_d20fe1c4ba1a4c75979000df22074700(_D_bucket_19335, _D_reached_19349, _delta_19333, _start_19334, D, G, _bucket_19345, _remaining_19346, _condition_19352, _init_arg_19377, _init_arg_19378)
            _D_bucket_19335 = glam_release!(_D_bucket_19335, glam_args)
            _remaining_19346 = glam_release!(_remaining_19346, glam_args)
            _active_19368 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19377[]) * Int(_init_arg_19378[]))), Int(_init_arg_19378[])), Int(_init_arg_19377[])))
            _init_arg_19377 = glam_release!(_init_arg_19377, glam_args)
            _init_arg_19378 = glam_release!(_init_arg_19378, glam_args)
            __active_19368_nnz_count_19397 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
            _init_arg_19379 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19380 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_active_19368, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19379, _init_arg_19380, _start_19334, D, G, ) = kernel_edd309592b6444288b5ae3870802886d(_D_reached_19349, _active_19368, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19379, _init_arg_19380)
            _D_reached_19349 = glam_release!(_D_reached_19349, glam_args)
            __D_reached_19349_new_19375 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19379[]) * Int(_init_arg_19380[]))), Int(_init_arg_19380[])), Int(_init_arg_19379[])))
            _init_arg_19379 = glam_release!(_init_arg_19379, glam_args)
            _init_arg_19380 = glam_release!(_init_arg_19380, glam_args)
            ___D_reached_19349_new_19375_nnz_count_19410 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19394 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19395 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19349_new_19375, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19394, _init_arg_19395, _start_19334, D, G, ) = kernel_9765817bcb6e42f585633d800372ff15(_active_19368, __D_reached_19349_new_19375, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19394, _init_arg_19395)
            _active_19368 = glam_release!(_active_19368, glam_args)
            __active_19368_alt_19393 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19394[]) * Int(_init_arg_19395[]))), Int(_init_arg_19395[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19394[]) + 1)), zeros(Bool, Int(_init_arg_19394[]) * Int(_init_arg_19395[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19394[])))
            _init_arg_19394 = glam_release!(_init_arg_19394, glam_args)
            _init_arg_19395 = glam_release!(_init_arg_19395, glam_args)
            _init_arg_19407 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19408 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19349_new_19375, __active_19368_alt_19393, _bucket_19345, _condition_19352, _delta_19333, _init_arg_19407, _init_arg_19408, _start_19334, D, G, ) = kernel_3bffb91e550447d7af9fe01bb464c35a(__D_reached_19349_new_19375, __active_19368_alt_19393, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, _init_arg_19407, _init_arg_19408)
            ___D_reached_19349_new_19375_alt_19406 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19407[]) * Int(_init_arg_19408[]))), Int(_init_arg_19408[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19407[]) + 1)), zeros(Bool, Int(_init_arg_19407[]) * Int(_init_arg_19408[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19407[])))
            _init_arg_19407 = glam_release!(_init_arg_19407, glam_args)
            _init_arg_19408 = glam_release!(_init_arg_19408, glam_args)
            _G_stored_19414 = glam_dimension_size(G, 1)
            _G_stored_19421 = glam_dimension_size(G, 1)
            while _condition_19352[]
                _condition_19352 = glam_release!(_condition_19352, glam_args)
                _lo_19347 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _hi_19348 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _active_19368 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19335_prev_19367 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19368_in_dense_19396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___D_reached_19349_new_19375_in_dense_19409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19368_nnz_count_19397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_e03b97b3b35f44b399cfa9f77b88f51d(_start_19334, _bucket_19345, _delta_19333, D, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, G, _lo_19347, _hi_19348, _active_19368, __D_bucket_19335_prev_19367, _changed_19376, __active_19368_in_dense_19396, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_nnz_count_19397, finch_size(D, 0), finch_size(D, 1))
                while _changed_19376[]
                    _changed_19376 = glam_release!(_changed_19376, glam_args)
                    ___D_reached_19349_new_19375_in_dense_19409 = glam_release!(___D_reached_19349_new_19375_in_dense_19409, glam_args)
                    if __active_19368_in_dense_19396[]
                        __active_19368_in_dense_19396 = glam_release!(__active_19368_in_dense_19396, glam_args)
                        __active_19368_stored_19412 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                        __active_19368_stored_19413 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                        ___D_reached_19349_new_19375_est_19415 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19349_new_19375_use_dense_19411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_387b2a4f5168430d82b9be3e9be1c87f(__active_19368_stored_19412, __active_19368_stored_19413, G, _G_stored_19414, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_est_19415, ___D_reached_19349_new_19375_use_dense_19411)
                        ___D_reached_19349_new_19375_est_19415 = glam_release!(___D_reached_19349_new_19375_est_19415, glam_args)
                        __active_19368_stored_19412 = glam_release!(__active_19368_stored_19412, glam_args)
                        __active_19368_stored_19413 = glam_release!(__active_19368_stored_19413, glam_args)
                        if ___D_reached_19349_new_19375_use_dense_19411[]
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                            __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                            __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19368, 0), finch_size(G, 1), ))
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_01ea79dd718a480681eb927471348c7d(_active_19368, G, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(_active_19368, 0), finch_size(_active_19368, 1), finch_size(G, 1))
                            ___D_reached_19349_new_19375_use_dense_19411 = glam_release!(___D_reached_19349_new_19375_use_dense_19411, glam_args)
                            ___D_reached_19349_new_19375_stored_19416 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                            ___D_reached_19349_new_19375_stored_19417 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                            ___D_reached_19349_new_19375_use_dense_19411 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19349_new_19375_to_sparse_19418 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_to_sparse_19418, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_7dceaaae70794eb491c9e96daa68c372(___D_reached_19349_new_19375_stored_19416, ___D_reached_19349_new_19375_stored_19417, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_use_dense_19411, ___D_reached_19349_new_19375_to_sparse_19418)
                            ___D_reached_19349_new_19375_stored_19416 = glam_release!(___D_reached_19349_new_19375_stored_19416, glam_args)
                            ___D_reached_19349_new_19375_stored_19417 = glam_release!(___D_reached_19349_new_19375_stored_19417, glam_args)
                            if ___D_reached_19349_new_19375_to_sparse_19418[]
                                ___D_reached_19349_new_19375_to_sparse_19418 = glam_release!(___D_reached_19349_new_19375_to_sparse_19418, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_6133c9eb68264ff888153b5ea5b01a03(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_alt_19406, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            else
                                ___D_reached_19349_new_19375_to_sparse_19418 = glam_release!(___D_reached_19349_new_19375_to_sparse_19418, glam_args)
                            end
                        else
                            ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                            ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(G, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_f07dabd738764db4a067155522bbfd21(_active_19368, G, ___D_reached_19349_new_19375_use_dense_19411, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_alt_19406, finch_size(_active_19368, 0), finch_size(_active_19368, 1), finch_size(G, 1))
                        end
                        ___D_reached_19349_new_19375_in_dense_19409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_7418dd19c66f4c1cb492afa371a5d7f8(___D_reached_19349_new_19375_use_dense_19411, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_in_dense_19409)
                        ___D_reached_19349_new_19375_use_dense_19411 = glam_release!(___D_reached_19349_new_19375_use_dense_19411, glam_args)
                    else
                        __active_19368_in_dense_19396 = glam_release!(__active_19368_in_dense_19396, glam_args)
                        ___active_19368_alt_19393_stored_19420 = glam_dimension_size(__active_19368_alt_19393, 1)
                        ___D_reached_19349_new_19375_est_19422 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19349_new_19375_use_dense_19419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_c14fc3d4d7ab46bdb47e6f830c594619(__active_19368_alt_19393, ___active_19368_alt_19393_stored_19420, G, _G_stored_19421, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, _G_stored_19414, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_est_19422, ___D_reached_19349_new_19375_use_dense_19419)
                        ___D_reached_19349_new_19375_est_19422 = glam_release!(___D_reached_19349_new_19375_est_19422, glam_args)
                        ___active_19368_alt_19393_stored_19420 = glam_release!(___active_19368_alt_19393_stored_19420, glam_args)
                        if ___D_reached_19349_new_19375_use_dense_19419[]
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                            __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                            __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19368_alt_19393, 0), finch_size(G, 1), ))
                            ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_2662628cc6f7408bac591c6182f4cb8c(__active_19368_alt_19393, G, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1), finch_size(G, 1))
                            ___D_reached_19349_new_19375_use_dense_19419 = glam_release!(___D_reached_19349_new_19375_use_dense_19419, glam_args)
                            ___D_reached_19349_new_19375_stored_19423 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                            ___D_reached_19349_new_19375_stored_19424 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                            ___D_reached_19349_new_19375_use_dense_19419 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19349_new_19375_to_sparse_19425 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_to_sparse_19425, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_7dceaaae70794eb491c9e96daa68c372(___D_reached_19349_new_19375_stored_19423, ___D_reached_19349_new_19375_stored_19424, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_use_dense_19419, ___D_reached_19349_new_19375_to_sparse_19425)
                            ___D_reached_19349_new_19375_stored_19423 = glam_release!(___D_reached_19349_new_19375_stored_19423, glam_args)
                            ___D_reached_19349_new_19375_stored_19424 = glam_release!(___D_reached_19349_new_19375_stored_19424, glam_args)
                            if ___D_reached_19349_new_19375_to_sparse_19425[]
                                ___D_reached_19349_new_19375_to_sparse_19425 = glam_release!(___D_reached_19349_new_19375_to_sparse_19425, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                                ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_6133c9eb68264ff888153b5ea5b01a03(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_alt_19406, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            else
                                ___D_reached_19349_new_19375_to_sparse_19425 = glam_release!(___D_reached_19349_new_19375_to_sparse_19425, glam_args)
                            end
                        else
                            ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
                            ___D_reached_19349_new_19375_alt_19406 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19368_alt_19393, 0), finch_size(G, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_fd51d8c21fb2426f941dcfec602c1e0a(__active_19368_alt_19393, G, ___D_reached_19349_new_19375_use_dense_19419, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, ___D_reached_19349_new_19375_alt_19406, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1), finch_size(G, 1))
                        end
                        ___D_reached_19349_new_19375_in_dense_19409 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_7418dd19c66f4c1cb492afa371a5d7f8(___D_reached_19349_new_19375_use_dense_19419, ___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ___D_reached_19349_new_19375_in_dense_19409)
                        ___D_reached_19349_new_19375_use_dense_19419 = glam_release!(___D_reached_19349_new_19375_use_dense_19419, glam_args)
                    end
                    if ___D_reached_19349_new_19375_in_dense_19409[]
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_268abb94a67e40b3aa22ac2b3e7623cd(D, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19349_new_19375_stored_19399 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 0)
                        ___D_reached_19349_new_19375_stored_19400 = glam_nnz(__D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, 1)
                        __active_19368_est_19401 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_43a19823f09e4d23aa1304b8f0c079ab(___D_reached_19349_new_19375_stored_19399, ___D_reached_19349_new_19375_stored_19400, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_est_19401, __active_19368_use_dense_19398)
                        ___D_reached_19349_new_19375_stored_19399 = glam_release!(___D_reached_19349_new_19375_stored_19399, glam_args)
                        ___D_reached_19349_new_19375_stored_19400 = glam_release!(___D_reached_19349_new_19375_stored_19400, glam_args)
                        __active_19368_est_19401 = glam_release!(__active_19368_est_19401, glam_args)
                        if __active_19368_use_dense_19398[]
                            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
                            _active_19368 = glam_release!(_active_19368, glam_args)
                            _active_19368 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                            __active_19368_nnz_count_19397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_fd24d5651b66403da9bbe69b00c89888(__D_reached_19349_new_19375, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _active_19368, __active_19368_nnz_count_19397, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                            __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                            __active_19368_stored_19402 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                            __active_19368_stored_19403 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                            __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19368_to_sparse_19404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_to_sparse_19404, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_f401a208759740da8bebb425b91daf86(__active_19368_stored_19402, __active_19368_stored_19403, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_use_dense_19398, __active_19368_to_sparse_19404)
                            __active_19368_stored_19402 = glam_release!(__active_19368_stored_19402, glam_args)
                            __active_19368_stored_19403 = glam_release!(__active_19368_stored_19403, glam_args)
                            if __active_19368_to_sparse_19404[]
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                                __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                                __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(_active_19368, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_ece520015b7d4afa9c993a28b5fa2900(_active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_alt_19393, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                            else
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                            end
                        else
                            __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                            __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_3a7af56259264594acb49b29b0ae39b7(__D_reached_19349_new_19375, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, __active_19368_alt_19393, finch_size(__D_reached_19349_new_19375, 0), finch_size(__D_reached_19349_new_19375, 1))
                        end
                    else
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_b6451466315d428bb889c52d6eba80a7(D, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, G, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19349_new_19375_stored_19399 = glam_dimension_size(___D_reached_19349_new_19375_alt_19406, 0)
                        ___D_reached_19349_new_19375_stored_19400 = glam_dimension_size(___D_reached_19349_new_19375_alt_19406, 1)
                        __active_19368_est_19401 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_43a19823f09e4d23aa1304b8f0c079ab(___D_reached_19349_new_19375_stored_19399, ___D_reached_19349_new_19375_stored_19400, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_est_19401, __active_19368_use_dense_19398)
                        ___D_reached_19349_new_19375_stored_19399 = glam_release!(___D_reached_19349_new_19375_stored_19399, glam_args)
                        ___D_reached_19349_new_19375_stored_19400 = glam_release!(___D_reached_19349_new_19375_stored_19400, glam_args)
                        __active_19368_est_19401 = glam_release!(__active_19368_est_19401, glam_args)
                        if __active_19368_use_dense_19398[]
                            __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
                            _active_19368 = glam_release!(_active_19368, glam_args)
                            _active_19368 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                            __active_19368_nnz_count_19397 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_nnz_count_19397, ) = kernel_36e3b36233934158981e023ca6e24319(___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _active_19368, __active_19368_nnz_count_19397, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                            __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                            __active_19368_stored_19402 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 0)
                            __active_19368_stored_19403 = glam_nnz(_active_19368, __active_19368_nnz_count_19397, 1)
                            __active_19368_use_dense_19398 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19368_to_sparse_19404 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_to_sparse_19404, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_f401a208759740da8bebb425b91daf86(__active_19368_stored_19402, __active_19368_stored_19403, _active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_use_dense_19398, __active_19368_to_sparse_19404)
                            __active_19368_stored_19402 = glam_release!(__active_19368_stored_19402, glam_args)
                            __active_19368_stored_19403 = glam_release!(__active_19368_stored_19403, glam_args)
                            if __active_19368_to_sparse_19404[]
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                                __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                                __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19368, 0), finch_size(_active_19368, 1), ))
                                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_ece520015b7d4afa9c993a28b5fa2900(_active_19368, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_alt_19393, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                            else
                                __active_19368_to_sparse_19404 = glam_release!(__active_19368_to_sparse_19404, glam_args)
                            end
                        else
                            __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
                            __active_19368_alt_19393 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                            (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_8e2a368c7dae4041b638f01ab79937f0(___D_reached_19349_new_19375_alt_19406, __D_bucket_19335_prev_19367, D, _lo_19347, _hi_19348, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, __active_19368_alt_19393, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                        end
                    end
                    __active_19368_in_dense_19396 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, __active_19368_use_dense_19398, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_fe2b41388a7b48e38098e3a98987eec7(__active_19368_use_dense_19398, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, __active_19368_in_dense_19396)
                    if __active_19368_use_dense_19398[]
                        __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                        _changed_19376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_513306c2c0054c7ba94c6f219badc584(_active_19368, D, _lo_19347, _hi_19348, __D_bucket_19335_prev_19367, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, G, _changed_19376, finch_size(_active_19368, 0), finch_size(_active_19368, 1))
                    else
                        __active_19368_use_dense_19398 = glam_release!(__active_19368_use_dense_19398, glam_args)
                        _changed_19376 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_bucket_19335_prev_19367, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _changed_19376, _delta_19333, _hi_19348, _lo_19347, _start_19334, D, G, ) = kernel_8b63d077e3104ef79454492866735bc5(__active_19368_alt_19393, D, _lo_19347, _hi_19348, __D_bucket_19335_prev_19367, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_in_dense_19396, _G_stored_19414, _G_stored_19421, _active_19368, _bucket_19345, _delta_19333, _start_19334, G, _changed_19376, finch_size(__active_19368_alt_19393, 0), finch_size(__active_19368_alt_19393, 1))
                    end
                end
                _changed_19376 = glam_release!(_changed_19376, glam_args)
                __active_19368_in_alt_19405 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, __active_19368_in_alt_19405, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ) = kernel_9392bc92dd0e4130b0a3ac31b5e4544f(__active_19368_in_dense_19396, ___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_dense_19409, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, __active_19368_in_alt_19405)
                __D_bucket_19335_prev_19367 = glam_release!(__D_bucket_19335_prev_19367, glam_args)
                __active_19368_in_dense_19396 = glam_release!(__active_19368_in_dense_19396, glam_args)
                __active_19368_nnz_count_19397 = glam_release!(__active_19368_nnz_count_19397, glam_args)
                _active_19368 = glam_release!(_active_19368, glam_args)
                _hi_19348 = glam_release!(_hi_19348, glam_args)
                _lo_19347 = glam_release!(_lo_19347, glam_args)
                if __active_19368_in_alt_19405[]
                    __active_19368_in_alt_19405 = glam_release!(__active_19368_in_alt_19405, glam_args)
                else
                    __active_19368_in_alt_19405 = glam_release!(__active_19368_in_alt_19405, glam_args)
                end
                ___D_reached_19349_new_19375_in_alt_19426 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19349_new_19375_alt_19406, ___D_reached_19349_new_19375_in_alt_19426, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ) = kernel_46521a5aa403457baac6c2ed78fa3242(___D_reached_19349_new_19375_in_dense_19409, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ___D_reached_19349_new_19375_in_alt_19426)
                ___D_reached_19349_new_19375_in_dense_19409 = glam_release!(___D_reached_19349_new_19375_in_dense_19409, glam_args)
                if ___D_reached_19349_new_19375_in_alt_19426[]
                    ___D_reached_19349_new_19375_in_alt_19426 = glam_release!(___D_reached_19349_new_19375_in_alt_19426, glam_args)
                    ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
                    __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
                    __D_reached_19349_new_19375 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1), ))
                    ___D_reached_19349_new_19375_nnz_count_19410 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, ___D_reached_19349_new_19375_nnz_count_19410, ) = kernel_122db60fe10c4c59aeabe43b12432586(___D_reached_19349_new_19375_alt_19406, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _delta_19333, _start_19334, D, G, __D_reached_19349_new_19375, ___D_reached_19349_new_19375_nnz_count_19410, finch_size(___D_reached_19349_new_19375_alt_19406, 0), finch_size(___D_reached_19349_new_19375_alt_19406, 1))
                else
                    ___D_reached_19349_new_19375_in_alt_19426 = glam_release!(___D_reached_19349_new_19375_in_alt_19426, glam_args)
                end
                _remaining_19346 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_19352 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, _bucket_19345, _condition_19352, _delta_19333, _start_19334, D, G, ) = kernel_6e52c32f40e84485ad89dc20bcedc571(_bucket_19345, D, _start_19334, _delta_19333, ___D_reached_19349_new_19375_alt_19406, __D_reached_19349_new_19375, __active_19368_alt_19393, _G_stored_19414, _G_stored_19421, G, _remaining_19346, _condition_19352, finch_size(D, 0), finch_size(D, 1))
                _remaining_19346 = glam_release!(_remaining_19346, glam_args)
            end
            _condition_19352 = glam_release!(_condition_19352, glam_args)
            ___D_reached_19349_new_19375_alt_19406 = glam_release!(___D_reached_19349_new_19375_alt_19406, glam_args)
            ___D_reached_19349_new_19375_nnz_count_19410 = glam_release!(___D_reached_19349_new_19375_nnz_count_19410, glam_args)
            __D_reached_19349_new_19375 = glam_release!(__D_reached_19349_new_19375, glam_args)
            __active_19368_alt_19393 = glam_release!(__active_19368_alt_19393, glam_args)
            _G_stored_19414 = glam_release!(_G_stored_19414, glam_args)
            _G_stored_19421 = glam_release!(_G_stored_19421, glam_args)
            _bucket_19345 = glam_release!(_bucket_19345, glam_args)
            _delta_19333 = glam_release!(_delta_19333, glam_args)
            _start_19334 = glam_release!(_start_19334, glam_args)
        else
            _condition_19364 = glam_release!(_condition_19364, glam_args)
            _G_L_19338 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _G_H_19341 = glam_acquire(glam_alloc_8, GLAM_POOL_8, (finch_size(G, 0), finch_size(G, 1), ))
            _init_arg_19358 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19359 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_bucket_19335, _G_H_19341, _G_L_19338, _delta_19333, _init_arg_19358, _init_arg_19359, _start_19334, D, ) = kernel_6d6bff5cbb0042d994f21dc1d3918fb8(_delta_19333, G, D, _D_bucket_19335, _start_19334, _G_L_19338, _G_H_19341, _init_arg_19358, _init_arg_19359, finch_size(G, 0), finch_size(G, 1))
            _D_reached_19357 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19358[]) * Int(_init_arg_19359[]))), Int(_init_arg_19359[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19358[]) + 1)), zeros(Bool, Int(_init_arg_19358[]) * Int(_init_arg_19359[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19358[])))
            _init_arg_19358 = glam_release!(_init_arg_19358, glam_args)
            _init_arg_19359 = glam_release!(_init_arg_19359, glam_args)
            _bucket_19353 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _remaining_19354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _condition_19363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            _init_arg_19383 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19384 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_D_reached_19357, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19383, _init_arg_19384, _start_19334, D, ) = kernel_dad4400bc84d435bb33ebd67a386a381(_D_bucket_19335, _D_reached_19357, _G_H_19341, _G_L_19338, _delta_19333, _start_19334, D, _bucket_19353, _remaining_19354, _condition_19363, _init_arg_19383, _init_arg_19384)
            _D_bucket_19335 = glam_release!(_D_bucket_19335, glam_args)
            _remaining_19354 = glam_release!(_remaining_19354, glam_args)
            _active_19370 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19383[]) * Int(_init_arg_19384[]))), Int(_init_arg_19384[])), Int(_init_arg_19383[])))
            _init_arg_19383 = glam_release!(_init_arg_19383, glam_args)
            _init_arg_19384 = glam_release!(_init_arg_19384, glam_args)
            __active_19370_nnz_count_19431 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
            _init_arg_19385 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19386 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (_G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19385, _init_arg_19386, _start_19334, D, ) = kernel_963f0b805f694aa4ac3ee516b7ecfd42(_D_reached_19357, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19385, _init_arg_19386)
            _D_reached_19357 = glam_release!(_D_reached_19357, glam_args)
            __D_reached_19357_new_19381 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19385[]) * Int(_init_arg_19386[]))), Int(_init_arg_19386[])), Int(_init_arg_19385[])))
            _init_arg_19385 = glam_release!(_init_arg_19385, glam_args)
            _init_arg_19386 = glam_release!(_init_arg_19386, glam_args)
            ___D_reached_19357_new_19381_nnz_count_19444 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
            _init_arg_19428 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19429 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19357_new_19381, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19428, _init_arg_19429, _start_19334, D, ) = kernel_c336a563df3e4a70b4ef6ec61b8dc5b7(_active_19370, __D_reached_19357_new_19381, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19428, _init_arg_19429)
            _active_19370 = glam_release!(_active_19370, glam_args)
            __active_19370_alt_19427 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19428[]) * Int(_init_arg_19429[]))), Int(_init_arg_19429[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19428[]) + 1)), zeros(Bool, Int(_init_arg_19428[]) * Int(_init_arg_19429[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19428[])))
            _init_arg_19428 = glam_release!(_init_arg_19428, glam_args)
            _init_arg_19429 = glam_release!(_init_arg_19429, glam_args)
            _init_arg_19441 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            _init_arg_19442 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
            (__D_reached_19357_new_19381, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _init_arg_19441, _init_arg_19442, _start_19334, D, ) = kernel_66b441a8d5c249aeb5977df7c04ccf2e(__D_reached_19357_new_19381, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, _init_arg_19441, _init_arg_19442)
            ___D_reached_19357_new_19381_alt_19440 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19441[]) * Int(_init_arg_19442[]))), Int(_init_arg_19442[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19441[]) + 1)), zeros(Bool, Int(_init_arg_19441[]) * Int(_init_arg_19442[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19441[])))
            _init_arg_19441 = glam_release!(_init_arg_19441, glam_args)
            _init_arg_19442 = glam_release!(_init_arg_19442, glam_args)
            __G_L_19338_stored_19448 = glam_dimension_size(_G_L_19338, 1)
            __G_L_19338_stored_19455 = glam_dimension_size(_G_L_19338, 1)
            while _condition_19363[]
                _condition_19363 = glam_release!(_condition_19363, glam_args)
                _lo_19355 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _hi_19356 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                _active_19370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                __D_bucket_19335_prev_19369 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _changed_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19370_in_dense_19430 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                ___D_reached_19357_new_19381_in_dense_19443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                __active_19370_nnz_count_19431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_17df93c4710b44b3839906eadc7b77c8(_start_19334, _bucket_19353, _delta_19333, D, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _lo_19355, _hi_19356, _active_19370, __D_bucket_19335_prev_19369, _changed_19382, __active_19370_in_dense_19430, ___D_reached_19357_new_19381_in_dense_19443, __active_19370_nnz_count_19431, finch_size(D, 0), finch_size(D, 1))
                while _changed_19382[]
                    _changed_19382 = glam_release!(_changed_19382, glam_args)
                    ___D_reached_19357_new_19381_in_dense_19443 = glam_release!(___D_reached_19357_new_19381_in_dense_19443, glam_args)
                    if __active_19370_in_dense_19430[]
                        __active_19370_in_dense_19430 = glam_release!(__active_19370_in_dense_19430, glam_args)
                        __active_19370_stored_19446 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                        __active_19370_stored_19447 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                        ___D_reached_19357_new_19381_est_19449 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19357_new_19381_use_dense_19445 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_cdd43865f9ef4272a7038fb5bb836d59(__active_19370_stored_19446, __active_19370_stored_19447, _G_L_19338, __G_L_19338_stored_19448, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_est_19449, ___D_reached_19357_new_19381_use_dense_19445)
                        ___D_reached_19357_new_19381_est_19449 = glam_release!(___D_reached_19357_new_19381_est_19449, glam_args)
                        __active_19370_stored_19446 = glam_release!(__active_19370_stored_19446, glam_args)
                        __active_19370_stored_19447 = glam_release!(__active_19370_stored_19447, glam_args)
                        if ___D_reached_19357_new_19381_use_dense_19445[]
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                            __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                            __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19370, 0), finch_size(_G_L_19338, 1), ))
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_91393070b56f43b19cf77ca66739520a(_active_19370, _G_L_19338, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(_active_19370, 0), finch_size(_active_19370, 1), finch_size(_G_L_19338, 1))
                            ___D_reached_19357_new_19381_use_dense_19445 = glam_release!(___D_reached_19357_new_19381_use_dense_19445, glam_args)
                            ___D_reached_19357_new_19381_stored_19450 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                            ___D_reached_19357_new_19381_stored_19451 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                            ___D_reached_19357_new_19381_use_dense_19445 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19357_new_19381_to_sparse_19452 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_to_sparse_19452, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_8d3a548396744aacaf06ab413232c48b(___D_reached_19357_new_19381_stored_19450, ___D_reached_19357_new_19381_stored_19451, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_use_dense_19445, ___D_reached_19357_new_19381_to_sparse_19452)
                            ___D_reached_19357_new_19381_stored_19450 = glam_release!(___D_reached_19357_new_19381_stored_19450, glam_args)
                            ___D_reached_19357_new_19381_stored_19451 = glam_release!(___D_reached_19357_new_19381_stored_19451, glam_args)
                            if ___D_reached_19357_new_19381_to_sparse_19452[]
                                ___D_reached_19357_new_19381_to_sparse_19452 = glam_release!(___D_reached_19357_new_19381_to_sparse_19452, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_90fb6789613843198b52b9682524566b(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            else
                                ___D_reached_19357_new_19381_to_sparse_19452 = glam_release!(___D_reached_19357_new_19381_to_sparse_19452, glam_args)
                            end
                        else
                            ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                            ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_G_L_19338, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_945aea5126784a8aa1f62bad0b805daf(_active_19370, _G_L_19338, ___D_reached_19357_new_19381_use_dense_19445, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(_active_19370, 0), finch_size(_active_19370, 1), finch_size(_G_L_19338, 1))
                        end
                        ___D_reached_19357_new_19381_in_dense_19443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_28f7714a2d364a93b3b7012459ce60f5(___D_reached_19357_new_19381_use_dense_19445, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_dense_19443)
                        ___D_reached_19357_new_19381_use_dense_19445 = glam_release!(___D_reached_19357_new_19381_use_dense_19445, glam_args)
                    else
                        __active_19370_in_dense_19430 = glam_release!(__active_19370_in_dense_19430, glam_args)
                        ___active_19370_alt_19427_stored_19454 = glam_dimension_size(__active_19370_alt_19427, 1)
                        ___D_reached_19357_new_19381_est_19456 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        ___D_reached_19357_new_19381_use_dense_19453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_b009c49c77ee488dba19d9f83635ee1f(__active_19370_alt_19427, ___active_19370_alt_19427_stored_19454, _G_L_19338, __G_L_19338_stored_19455, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_est_19456, ___D_reached_19357_new_19381_use_dense_19453)
                        ___D_reached_19357_new_19381_est_19456 = glam_release!(___D_reached_19357_new_19381_est_19456, glam_args)
                        ___active_19370_alt_19427_stored_19454 = glam_release!(___active_19370_alt_19427_stored_19454, glam_args)
                        if ___D_reached_19357_new_19381_use_dense_19453[]
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                            __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                            __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19370_alt_19427, 0), finch_size(_G_L_19338, 1), ))
                            ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_9c11b03dfa664b16b0cd3aadb9b34fa1(__active_19370_alt_19427, _G_L_19338, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1), finch_size(_G_L_19338, 1))
                            ___D_reached_19357_new_19381_use_dense_19453 = glam_release!(___D_reached_19357_new_19381_use_dense_19453, glam_args)
                            ___D_reached_19357_new_19381_stored_19457 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                            ___D_reached_19357_new_19381_stored_19458 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                            ___D_reached_19357_new_19381_use_dense_19453 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            ___D_reached_19357_new_19381_to_sparse_19459 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_to_sparse_19459, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_8d3a548396744aacaf06ab413232c48b(___D_reached_19357_new_19381_stored_19457, ___D_reached_19357_new_19381_stored_19458, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_use_dense_19453, ___D_reached_19357_new_19381_to_sparse_19459)
                            ___D_reached_19357_new_19381_stored_19457 = glam_release!(___D_reached_19357_new_19381_stored_19457, glam_args)
                            ___D_reached_19357_new_19381_stored_19458 = glam_release!(___D_reached_19357_new_19381_stored_19458, glam_args)
                            if ___D_reached_19357_new_19381_to_sparse_19459[]
                                ___D_reached_19357_new_19381_to_sparse_19459 = glam_release!(___D_reached_19357_new_19381_to_sparse_19459, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                                ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_90fb6789613843198b52b9682524566b(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            else
                                ___D_reached_19357_new_19381_to_sparse_19459 = glam_release!(___D_reached_19357_new_19381_to_sparse_19459, glam_args)
                            end
                        else
                            ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
                            ___D_reached_19357_new_19381_alt_19440 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19370_alt_19427, 0), finch_size(_G_L_19338, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_ecf49b77e815473e9f8f5672ff72e118(__active_19370_alt_19427, _G_L_19338, ___D_reached_19357_new_19381_use_dense_19453, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, _G_H_19341, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_alt_19440, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1), finch_size(_G_L_19338, 1))
                        end
                        ___D_reached_19357_new_19381_in_dense_19443 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_28f7714a2d364a93b3b7012459ce60f5(___D_reached_19357_new_19381_use_dense_19453, ___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_dense_19443)
                        ___D_reached_19357_new_19381_use_dense_19453 = glam_release!(___D_reached_19357_new_19381_use_dense_19453, glam_args)
                    end
                    if ___D_reached_19357_new_19381_in_dense_19443[]
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_de3eb2b5e94d4fcf9064d36e26cc92d6(D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19357_new_19381_stored_19433 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 0)
                        ___D_reached_19357_new_19381_stored_19434 = glam_nnz(__D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, 1)
                        __active_19370_est_19435 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_041eeb5b5fb641ecad555cbadcd61cfc(___D_reached_19357_new_19381_stored_19433, ___D_reached_19357_new_19381_stored_19434, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_est_19435, __active_19370_use_dense_19432)
                        ___D_reached_19357_new_19381_stored_19433 = glam_release!(___D_reached_19357_new_19381_stored_19433, glam_args)
                        ___D_reached_19357_new_19381_stored_19434 = glam_release!(___D_reached_19357_new_19381_stored_19434, glam_args)
                        __active_19370_est_19435 = glam_release!(__active_19370_est_19435, glam_args)
                        if __active_19370_use_dense_19432[]
                            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
                            _active_19370 = glam_release!(_active_19370, glam_args)
                            _active_19370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                            __active_19370_nnz_count_19431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_17bcb6ecafb84cae83dd2df6fea4395a(__D_reached_19357_new_19381, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _active_19370, __active_19370_nnz_count_19431, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                            __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                            __active_19370_stored_19436 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                            __active_19370_stored_19437 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                            __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19370_to_sparse_19438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_to_sparse_19438, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_539f33ee364a418cb38917e4cbb394a1(__active_19370_stored_19436, __active_19370_stored_19437, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_use_dense_19432, __active_19370_to_sparse_19438)
                            __active_19370_stored_19436 = glam_release!(__active_19370_stored_19436, glam_args)
                            __active_19370_stored_19437 = glam_release!(__active_19370_stored_19437, glam_args)
                            if __active_19370_to_sparse_19438[]
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                                __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                                __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_active_19370, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_38e5b3b952554fbba241c6dbbc9b7d76(_active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_alt_19427, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                            else
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                            end
                        else
                            __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                            __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_35d6f8360a7b487db896c0e20e668b16(__D_reached_19357_new_19381, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, __active_19370_alt_19427, finch_size(__D_reached_19357_new_19381, 0), finch_size(__D_reached_19357_new_19381, 1))
                        end
                    else
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_57fc85a303b845e3bae3b8bcafcc4bc8(D, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, finch_size(D, 0), finch_size(D, 1))
                        ___D_reached_19357_new_19381_stored_19433 = glam_dimension_size(___D_reached_19357_new_19381_alt_19440, 0)
                        ___D_reached_19357_new_19381_stored_19434 = glam_dimension_size(___D_reached_19357_new_19381_alt_19440, 1)
                        __active_19370_est_19435 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                        __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_041eeb5b5fb641ecad555cbadcd61cfc(___D_reached_19357_new_19381_stored_19433, ___D_reached_19357_new_19381_stored_19434, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_est_19435, __active_19370_use_dense_19432)
                        ___D_reached_19357_new_19381_stored_19433 = glam_release!(___D_reached_19357_new_19381_stored_19433, glam_args)
                        ___D_reached_19357_new_19381_stored_19434 = glam_release!(___D_reached_19357_new_19381_stored_19434, glam_args)
                        __active_19370_est_19435 = glam_release!(__active_19370_est_19435, glam_args)
                        if __active_19370_use_dense_19432[]
                            __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
                            _active_19370 = glam_release!(_active_19370, glam_args)
                            _active_19370 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                            __active_19370_nnz_count_19431 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_nnz_count_19431, ) = kernel_0219a65c2ddc4ccd8137b28e9c2fbc14(___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _active_19370, __active_19370_nnz_count_19431, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                            __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                            __active_19370_stored_19436 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 0)
                            __active_19370_stored_19437 = glam_nnz(_active_19370, __active_19370_nnz_count_19431, 1)
                            __active_19370_use_dense_19432 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            __active_19370_to_sparse_19438 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_to_sparse_19438, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_539f33ee364a418cb38917e4cbb394a1(__active_19370_stored_19436, __active_19370_stored_19437, _active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_use_dense_19432, __active_19370_to_sparse_19438)
                            __active_19370_stored_19436 = glam_release!(__active_19370_stored_19436, glam_args)
                            __active_19370_stored_19437 = glam_release!(__active_19370_stored_19437, glam_args)
                            if __active_19370_to_sparse_19438[]
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                                __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                                __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19370, 0), finch_size(_active_19370, 1), ))
                                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_38e5b3b952554fbba241c6dbbc9b7d76(_active_19370, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_alt_19427, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                            else
                                __active_19370_to_sparse_19438 = glam_release!(__active_19370_to_sparse_19438, glam_args)
                            end
                        else
                            __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
                            __active_19370_alt_19427 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                            (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_7b20a4caf8254089b93b4c2cf7e27fb8(___D_reached_19357_new_19381_alt_19440, __D_bucket_19335_prev_19369, D, _lo_19355, _hi_19356, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, __active_19370_alt_19427, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                        end
                    end
                    __active_19370_in_dense_19430 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, __active_19370_use_dense_19432, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_87cfefab9b81426ab92b0d7aa9f5e0fb(__active_19370_use_dense_19432, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_in_dense_19430)
                    if __active_19370_use_dense_19432[]
                        __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                        _changed_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_a76ae78d307c4c7a912056b351133d91(_active_19370, D, _lo_19355, _hi_19356, __D_bucket_19335_prev_19369, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _start_19334, _changed_19382, finch_size(_active_19370, 0), finch_size(_active_19370, 1))
                    else
                        __active_19370_use_dense_19432 = glam_release!(__active_19370_use_dense_19432, glam_args)
                        _changed_19382 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                        (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_bucket_19335_prev_19369, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _changed_19382, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_c97bf9020e744c5cadafe2f92360fb90(__active_19370_alt_19427, D, _lo_19355, _hi_19356, __D_bucket_19335_prev_19369, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_in_dense_19430, _G_H_19341, _G_L_19338, _active_19370, _bucket_19353, _delta_19333, _start_19334, _changed_19382, finch_size(__active_19370_alt_19427, 0), finch_size(__active_19370_alt_19427, 1))
                    end
                end
                _changed_19382 = glam_release!(_changed_19382, glam_args)
                __active_19370_in_alt_19439 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, __active_19370_in_alt_19439, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_555912adcdd4490db58119803eb3b897(__active_19370_in_dense_19430, ___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_dense_19443, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __active_19370_in_alt_19439)
                __D_bucket_19335_prev_19369 = glam_release!(__D_bucket_19335_prev_19369, glam_args)
                __active_19370_in_dense_19430 = glam_release!(__active_19370_in_dense_19430, glam_args)
                __active_19370_nnz_count_19431 = glam_release!(__active_19370_nnz_count_19431, glam_args)
                _active_19370 = glam_release!(_active_19370, glam_args)
                if __active_19370_in_alt_19439[]
                    __active_19370_in_alt_19439 = glam_release!(__active_19370_in_alt_19439, glam_args)
                else
                    __active_19370_in_alt_19439 = glam_release!(__active_19370_in_alt_19439, glam_args)
                end
                ___D_reached_19357_new_19381_in_alt_19460 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19357_new_19381_alt_19440, ___D_reached_19357_new_19381_in_alt_19460, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ) = kernel_b678a406bbdb4f7e801e7ca26452d1ae(___D_reached_19357_new_19381_in_dense_19443, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_in_alt_19460)
                ___D_reached_19357_new_19381_in_dense_19443 = glam_release!(___D_reached_19357_new_19381_in_dense_19443, glam_args)
                if ___D_reached_19357_new_19381_in_alt_19460[]
                    ___D_reached_19357_new_19381_in_alt_19460 = glam_release!(___D_reached_19357_new_19381_in_alt_19460, glam_args)
                    ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
                    __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
                    __D_reached_19357_new_19381 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1), ))
                    ___D_reached_19357_new_19381_nnz_count_19444 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, ___D_reached_19357_new_19381_nnz_count_19444, ) = kernel_4db52f4b37c843e7a71e6305e6bbe966(___D_reached_19357_new_19381_alt_19440, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _delta_19333, _hi_19356, _lo_19355, _start_19334, D, __D_reached_19357_new_19381, ___D_reached_19357_new_19381_nnz_count_19444, finch_size(___D_reached_19357_new_19381_alt_19440, 0), finch_size(___D_reached_19357_new_19381_alt_19440, 1))
                else
                    ___D_reached_19357_new_19381_in_alt_19460 = glam_release!(___D_reached_19357_new_19381_in_alt_19460, glam_args)
                end
                _D_bucket_19335 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
                _D_reached_heavy_19360 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(D, 0), finch_size(D, 1), ))
                _remaining_19354 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                _condition_19363 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_H_19341, _G_L_19338, _bucket_19353, _condition_19363, _delta_19333, _start_19334, D, ) = kernel_37d10c55021c4cd1a42595c5755043ac(D, _lo_19355, _hi_19356, _G_H_19341, _bucket_19353, _start_19334, _delta_19333, ___D_reached_19357_new_19381_alt_19440, __D_reached_19357_new_19381, __G_L_19338_stored_19448, __G_L_19338_stored_19455, __active_19370_alt_19427, _G_L_19338, _D_bucket_19335, _D_reached_heavy_19360, _remaining_19354, _condition_19363, finch_size(D, 0), finch_size(D, 1))
                _D_bucket_19335 = glam_release!(_D_bucket_19335, glam_args)
                _D_reached_heavy_19360 = glam_release!(_D_reached_heavy_19360, glam_args)
                _hi_19356 = glam_release!(_hi_19356, glam_args)
                _lo_19355 = glam_release!(_lo_19355, glam_args)
                _remaining_19354 = glam_release!(_remaining_19354, glam_args)
            end
            _condition_19363 = glam_release!(_condition_19363, glam_args)
            ___D_reached_19357_new_19381_alt_19440 = glam_release!(___D_reached_19357_new_19381_alt_19440, glam_args)
            ___D_reached_19357_new_19381_nnz_count_19444 = glam_release!(___D_reached_19357_new_19381_nnz_count_19444, glam_args)
            __D_reached_19357_new_19381 = glam_release!(__D_reached_19357_new_19381, glam_args)
            __G_L_19338_stored_19448 = glam_release!(__G_L_19338_stored_19448, glam_args)
            __G_L_19338_stored_19455 = glam_release!(__G_L_19338_stored_19455, glam_args)
            __active_19370_alt_19427 = glam_release!(__active_19370_alt_19427, glam_args)
            _G_H_19341 = glam_release!(_G_H_19341, glam_args)
            _G_L_19338 = glam_release!(_G_L_19338, glam_args)
            _bucket_19353 = glam_release!(_bucket_19353, glam_args)
            _delta_19333 = glam_release!(_delta_19333, glam_args)
            _start_19334 = glam_release!(_start_19334, glam_args)
        end
    else
        _condition_19366 = glam_release!(_condition_19366, glam_args)
        _active_19374 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
        _D_prev_19373 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), finch_size(D, 1), ))
        _init_arg_19391 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19392 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        __active_19374_nnz_count_19465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_prev_19373, _active_19374, _init_arg_19391, _init_arg_19392, D, G, __active_19374_nnz_count_19465, ) = kernel_fe2d67c2629a4e5bb1b3cb72231eaf71(D, D_new, G, _active_19374, _D_prev_19373, _init_arg_19391, _init_arg_19392, __active_19374_nnz_count_19465, finch_size(D, 0), finch_size(D, 1))
        D_new = glam_release!(D_new, glam_args)
        _D_new_new_19387 = Finch.Tensor(Finch.DenseLevel(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19391[]) * Int(_init_arg_19392[]))), Int(_init_arg_19392[])), Int(_init_arg_19391[])))
        _init_arg_19391 = glam_release!(_init_arg_19391, glam_args)
        _init_arg_19392 = glam_release!(_init_arg_19392, glam_args)
        __D_new_new_19387_nnz_count_19480 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
        _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19462 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19463 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (_D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, _init_arg_19462, _init_arg_19463, D, G, ) = kernel_05ebf63f9684421fa3ddefde6159dc29(_active_19374, _D_new_new_19387, _D_prev_19373, D, G, _changed_19388, _init_arg_19462, _init_arg_19463)
        __active_19374_alt_19461 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19462[]) * Int(_init_arg_19463[]))), Int(_init_arg_19463[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19462[]) + 1)), zeros(Bool, Int(_init_arg_19462[]) * Int(_init_arg_19463[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19462[])))
        _init_arg_19462 = glam_release!(_init_arg_19462, glam_args)
        _init_arg_19463 = glam_release!(_init_arg_19463, glam_args)
        __active_19374_in_dense_19464 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        _init_arg_19477 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        _init_arg_19478 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
        (__active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, _init_arg_19477, _init_arg_19478, D, G, ) = kernel_d95ff51accd5406dadcf186093459c85(_D_new_new_19387, __active_19374_alt_19461, _D_prev_19373, _active_19374, _changed_19388, D, G, __active_19374_in_dense_19464, _init_arg_19477, _init_arg_19478)
        __D_new_new_19387_alt_19476 = Finch.Tensor(Finch.DenseLevel(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_19477[]) * Int(_init_arg_19478[]))), Int(_init_arg_19478[]), Finch.PlusOneVector(zeros(Int64, Int(_init_arg_19477[]) + 1)), zeros(Bool, Int(_init_arg_19477[]) * Int(_init_arg_19478[])), Finch.PlusOneVector(Int64[])), Int(_init_arg_19477[])))
        _init_arg_19477 = glam_release!(_init_arg_19477, glam_args)
        _init_arg_19478 = glam_release!(_init_arg_19478, glam_args)
        __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, D, G, ) = kernel_b4de3f44b8c24229b0ba2f051f3e49ad(__D_new_new_19387_alt_19476, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _active_19374, _changed_19388, D, G, __D_new_new_19387_in_dense_19479)
        _G_stored_19484 = glam_dimension_size(G, 1)
        _G_stored_19491 = glam_dimension_size(G, 1)
        while _changed_19388[]
            _changed_19388 = glam_release!(_changed_19388, glam_args)
            __D_new_new_19387_in_dense_19479 = glam_release!(__D_new_new_19387_in_dense_19479, glam_args)
            if __active_19374_in_dense_19464[]
                __active_19374_in_dense_19464 = glam_release!(__active_19374_in_dense_19464, glam_args)
                __active_19374_stored_19482 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 0)
                __active_19374_stored_19483 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 1)
                __D_new_new_19387_est_19485 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __D_new_new_19387_use_dense_19481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_8e63b393551443d7bb83391a39db8884(__active_19374_stored_19482, __active_19374_stored_19483, G, _G_stored_19484, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19491, _active_19374, D, __D_new_new_19387_est_19485, __D_new_new_19387_use_dense_19481)
                __D_new_new_19387_est_19485 = glam_release!(__D_new_new_19387_est_19485, glam_args)
                __active_19374_stored_19482 = glam_release!(__active_19374_stored_19482, glam_args)
                __active_19374_stored_19483 = glam_release!(__active_19374_stored_19483, glam_args)
                if __D_new_new_19387_use_dense_19481[]
                    __D_new_new_19387_nnz_count_19480 = glam_release!(__D_new_new_19387_nnz_count_19480, glam_args)
                    _D_new_new_19387 = glam_release!(_D_new_new_19387, glam_args)
                    _D_new_new_19387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_active_19374, 0), finch_size(G, 1), ))
                    __D_new_new_19387_nnz_count_19480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_nnz_count_19480, ) = kernel_983647fac5124e0d9982aaa187eddfd7(_active_19374, G, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, _D_new_new_19387, __D_new_new_19387_nnz_count_19480, finch_size(_active_19374, 0), finch_size(_active_19374, 1), finch_size(G, 1))
                    __D_new_new_19387_use_dense_19481 = glam_release!(__D_new_new_19387_use_dense_19481, glam_args)
                    __D_new_new_19387_stored_19486 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                    __D_new_new_19387_stored_19487 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                    __D_new_new_19387_use_dense_19481 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_19387_to_sparse_19488 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_to_sparse_19488, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_ddce00764771428c879ea0bd6fae4a92(__D_new_new_19387_stored_19486, __D_new_new_19387_stored_19487, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_use_dense_19481, __D_new_new_19387_to_sparse_19488)
                    __D_new_new_19387_stored_19486 = glam_release!(__D_new_new_19387_stored_19486, glam_args)
                    __D_new_new_19387_stored_19487 = glam_release!(__D_new_new_19387_stored_19487, glam_args)
                    if __D_new_new_19387_to_sparse_19488[]
                        __D_new_new_19387_to_sparse_19488 = glam_release!(__D_new_new_19387_to_sparse_19488, glam_args)
                        __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                        __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(_D_new_new_19387, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_alt_19476, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    else
                        __D_new_new_19387_to_sparse_19488 = glam_release!(__D_new_new_19387_to_sparse_19488, glam_args)
                    end
                else
                    __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                    __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(G, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_ff4a5a63f2a24bbd826e586c12a9182d(_active_19374, G, __D_new_new_19387_use_dense_19481, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, __D_new_new_19387_alt_19476, finch_size(_active_19374, 0), finch_size(_active_19374, 1), finch_size(G, 1))
                end
                __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_773c82f5cf264bc4ba998867056dc0fc(__D_new_new_19387_use_dense_19481, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_in_dense_19479)
                __D_new_new_19387_use_dense_19481 = glam_release!(__D_new_new_19387_use_dense_19481, glam_args)
            else
                __active_19374_in_dense_19464 = glam_release!(__active_19374_in_dense_19464, glam_args)
                ___active_19374_alt_19461_stored_19490 = glam_dimension_size(__active_19374_alt_19461, 1)
                __D_new_new_19387_est_19492 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __D_new_new_19387_use_dense_19489 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_7f62267e304842cca1b4df90657a79f2(__active_19374_alt_19461, ___active_19374_alt_19461_stored_19490, G, _G_stored_19491, _D_new_new_19387, __D_new_new_19387_alt_19476, _D_prev_19373, _G_stored_19484, _active_19374, D, __D_new_new_19387_est_19492, __D_new_new_19387_use_dense_19489)
                ___active_19374_alt_19461_stored_19490 = glam_release!(___active_19374_alt_19461_stored_19490, glam_args)
                __D_new_new_19387_est_19492 = glam_release!(__D_new_new_19387_est_19492, glam_args)
                if __D_new_new_19387_use_dense_19489[]
                    __D_new_new_19387_nnz_count_19480 = glam_release!(__D_new_new_19387_nnz_count_19480, glam_args)
                    _D_new_new_19387 = glam_release!(_D_new_new_19387, glam_args)
                    _D_new_new_19387 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__active_19374_alt_19461, 0), finch_size(G, 1), ))
                    __D_new_new_19387_nnz_count_19480 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_nnz_count_19480, ) = kernel_77008f9fa9b145ed9996776b5d78bd2f(__active_19374_alt_19461, G, __D_new_new_19387_alt_19476, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, _D_new_new_19387, __D_new_new_19387_nnz_count_19480, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1), finch_size(G, 1))
                    __D_new_new_19387_use_dense_19489 = glam_release!(__D_new_new_19387_use_dense_19489, glam_args)
                    __D_new_new_19387_stored_19493 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                    __D_new_new_19387_stored_19494 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                    __D_new_new_19387_use_dense_19489 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __D_new_new_19387_to_sparse_19495 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_to_sparse_19495, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_ddce00764771428c879ea0bd6fae4a92(__D_new_new_19387_stored_19493, __D_new_new_19387_stored_19494, _D_new_new_19387, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_use_dense_19489, __D_new_new_19387_to_sparse_19495)
                    __D_new_new_19387_stored_19493 = glam_release!(__D_new_new_19387_stored_19493, glam_args)
                    __D_new_new_19387_stored_19494 = glam_release!(__D_new_new_19387_stored_19494, glam_args)
                    if __D_new_new_19387_to_sparse_19495[]
                        __D_new_new_19387_to_sparse_19495 = glam_release!(__D_new_new_19387_to_sparse_19495, glam_args)
                        __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                        __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_cfc68a4b1fdd4b5c9a3542d1b531484c(_D_new_new_19387, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_alt_19476, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    else
                        __D_new_new_19387_to_sparse_19495 = glam_release!(__D_new_new_19387_to_sparse_19495, glam_args)
                    end
                else
                    __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
                    __D_new_new_19387_alt_19476 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__active_19374_alt_19461, 0), finch_size(G, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_use_dense_19489, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_f01ac1e2223449ef928e0297de5267c2(__active_19374_alt_19461, G, __D_new_new_19387_use_dense_19489, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, __D_new_new_19387_alt_19476, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1), finch_size(G, 1))
                end
                __D_new_new_19387_in_dense_19479 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_773c82f5cf264bc4ba998867056dc0fc(__D_new_new_19387_use_dense_19489, __D_new_new_19387_alt_19476, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __D_new_new_19387_in_dense_19479)
                __D_new_new_19387_use_dense_19489 = glam_release!(__D_new_new_19387_use_dense_19489, glam_args)
            end
            if __D_new_new_19387_in_dense_19479[]
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_4937a05ba3214b67a3888a9b50d7d294(D, _D_new_new_19387, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_19467 = glam_dimension_size(D, 0)
                _D_stored_19468 = glam_dimension_size(D, 1)
                __D_new_new_19387_stored_19469 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 0)
                __D_new_new_19387_stored_19470 = glam_nnz(_D_new_new_19387, __D_new_new_19387_nnz_count_19480, 1)
                __active_19374_est_19471 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_01de7fe6dfeb4ee2babaf799051ee52d(_D_stored_19467, _D_stored_19468, __D_new_new_19387_stored_19469, __D_new_new_19387_stored_19470, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_est_19471, __active_19374_use_dense_19466)
                __D_new_new_19387_stored_19469 = glam_release!(__D_new_new_19387_stored_19469, glam_args)
                __D_new_new_19387_stored_19470 = glam_release!(__D_new_new_19387_stored_19470, glam_args)
                __active_19374_est_19471 = glam_release!(__active_19374_est_19471, glam_args)
                _D_stored_19467 = glam_release!(_D_stored_19467, glam_args)
                _D_stored_19468 = glam_release!(_D_stored_19468, glam_args)
                if __active_19374_use_dense_19466[]
                    __active_19374_nnz_count_19465 = glam_release!(__active_19374_nnz_count_19465, glam_args)
                    _active_19374 = glam_release!(_active_19374, glam_args)
                    _active_19374 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                    __active_19374_nnz_count_19465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_nnz_count_19465, ) = kernel_e5846de359de45d68261b6812536d79d(_D_new_new_19387, _D_prev_19373, D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _G_stored_19484, _G_stored_19491, G, _active_19374, __active_19374_nnz_count_19465, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                    __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                    __active_19374_stored_19472 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 0)
                    __active_19374_stored_19473 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 1)
                    __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_19374_to_sparse_19474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_to_sparse_19474, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_566fba6f2f1e4c39ada56fd794d3916c(__active_19374_stored_19472, __active_19374_stored_19473, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_use_dense_19466, __active_19374_to_sparse_19474)
                    __active_19374_stored_19472 = glam_release!(__active_19374_stored_19472, glam_args)
                    __active_19374_stored_19473 = glam_release!(__active_19374_stored_19473, glam_args)
                    if __active_19374_to_sparse_19474[]
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                        __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                        __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(_active_19374, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_e41271da09b04a009093618636e9b96f(_active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_alt_19461, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
                    else
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                    end
                else
                    __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                    __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_0b2c6e07a06b43c39b03f46fe1def3d3(_D_new_new_19387, _D_prev_19373, D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _G_stored_19484, _G_stored_19491, _active_19374, G, __active_19374_alt_19461, finch_size(_D_new_new_19387, 0), finch_size(_D_new_new_19387, 1))
                end
            else
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_e9a82d73dea14c65986f95be596d7261(D, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, G, finch_size(D, 0), finch_size(D, 1))
                _D_stored_19467 = glam_dimension_size(D, 0)
                _D_stored_19468 = glam_dimension_size(D, 1)
                __D_new_new_19387_stored_19469 = glam_dimension_size(__D_new_new_19387_alt_19476, 0)
                __D_new_new_19387_stored_19470 = glam_dimension_size(__D_new_new_19387_alt_19476, 1)
                __active_19374_est_19471 = glam_acquire(glam_alloc_5, GLAM_POOL_5, ())
                __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_01de7fe6dfeb4ee2babaf799051ee52d(_D_stored_19467, _D_stored_19468, __D_new_new_19387_stored_19469, __D_new_new_19387_stored_19470, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_est_19471, __active_19374_use_dense_19466)
                __D_new_new_19387_stored_19469 = glam_release!(__D_new_new_19387_stored_19469, glam_args)
                __D_new_new_19387_stored_19470 = glam_release!(__D_new_new_19387_stored_19470, glam_args)
                __active_19374_est_19471 = glam_release!(__active_19374_est_19471, glam_args)
                _D_stored_19467 = glam_release!(_D_stored_19467, glam_args)
                _D_stored_19468 = glam_release!(_D_stored_19468, glam_args)
                if __active_19374_use_dense_19466[]
                    __active_19374_nnz_count_19465 = glam_release!(__active_19374_nnz_count_19465, glam_args)
                    _active_19374 = glam_release!(_active_19374, glam_args)
                    _active_19374 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1), ))
                    __active_19374_nnz_count_19465 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_nnz_count_19465, ) = kernel_ba5d0ecd2e854517946b07609fe10840(__D_new_new_19387_alt_19476, _D_prev_19373, D, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _G_stored_19484, _G_stored_19491, G, _active_19374, __active_19374_nnz_count_19465, finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1))
                    __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                    __active_19374_stored_19472 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 0)
                    __active_19374_stored_19473 = glam_nnz(_active_19374, __active_19374_nnz_count_19465, 1)
                    __active_19374_use_dense_19466 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    __active_19374_to_sparse_19474 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_to_sparse_19474, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_566fba6f2f1e4c39ada56fd794d3916c(__active_19374_stored_19472, __active_19374_stored_19473, _active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_use_dense_19466, __active_19374_to_sparse_19474)
                    __active_19374_stored_19472 = glam_release!(__active_19374_stored_19472, glam_args)
                    __active_19374_stored_19473 = glam_release!(__active_19374_stored_19473, glam_args)
                    if __active_19374_to_sparse_19474[]
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                        __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                        __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(_active_19374, 0), finch_size(_active_19374, 1), ))
                        (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_e41271da09b04a009093618636e9b96f(_active_19374, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, D, G, __active_19374_alt_19461, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
                    else
                        __active_19374_to_sparse_19474 = glam_release!(__active_19374_to_sparse_19474, glam_args)
                    end
                else
                    __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
                    __active_19374_alt_19461 = glam_acquire(glam_alloc_7, GLAM_POOL_7, (finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1), ))
                    (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_a8f11750adf14401bd26fa14887302f5(__D_new_new_19387_alt_19476, _D_prev_19373, D, __D_new_new_19387_in_dense_19479, __active_19374_use_dense_19466, _D_new_new_19387, _G_stored_19484, _G_stored_19491, _active_19374, G, __active_19374_alt_19461, finch_size(__D_new_new_19387_alt_19476, 0), finch_size(__D_new_new_19387_alt_19476, 1))
                end
            end
            __active_19374_in_dense_19464 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, __active_19374_use_dense_19466, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, ) = kernel_69d9e05049b345d0aa182baf656374a8(__active_19374_use_dense_19466, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, D, G, __active_19374_in_dense_19464)
            if __active_19374_use_dense_19466[]
                __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, _changed_19388, D, G, ) = kernel_60d664108efd432485c5f1f6eb092dbd(_active_19374, D, _D_prev_19373, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _G_stored_19484, _G_stored_19491, G, _changed_19388, finch_size(_active_19374, 0), finch_size(_active_19374, 1))
            else
                __active_19374_use_dense_19466 = glam_release!(__active_19374_use_dense_19466, glam_args)
                _changed_19388 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
                (__D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_alt_19461, __active_19374_in_dense_19464, _D_new_new_19387, _D_prev_19373, _G_stored_19484, _G_stored_19491, _active_19374, _changed_19388, D, G, ) = kernel_4ccb022b0b6f49c7928cd93eae302839(__active_19374_alt_19461, D, _D_prev_19373, __D_new_new_19387_alt_19476, __D_new_new_19387_in_dense_19479, __active_19374_in_dense_19464, _D_new_new_19387, _G_stored_19484, _G_stored_19491, _active_19374, G, _changed_19388, finch_size(__active_19374_alt_19461, 0), finch_size(__active_19374_alt_19461, 1))
            end
        end
        _changed_19388 = glam_release!(_changed_19388, glam_args)
        __active_19374_in_alt_19475 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_19387_in_dense_19479, __active_19374_in_alt_19475, D, ) = kernel_e70d128c96a24ee8bb9574ba3b388027(__active_19374_in_dense_19464, __D_new_new_19387_in_dense_19479, D, __active_19374_in_alt_19475)
        __D_new_new_19387_alt_19476 = glam_release!(__D_new_new_19387_alt_19476, glam_args)
        __D_new_new_19387_nnz_count_19480 = glam_release!(__D_new_new_19387_nnz_count_19480, glam_args)
        __active_19374_alt_19461 = glam_release!(__active_19374_alt_19461, glam_args)
        __active_19374_in_dense_19464 = glam_release!(__active_19374_in_dense_19464, glam_args)
        __active_19374_nnz_count_19465 = glam_release!(__active_19374_nnz_count_19465, glam_args)
        _D_new_new_19387 = glam_release!(_D_new_new_19387, glam_args)
        _D_prev_19373 = glam_release!(_D_prev_19373, glam_args)
        _G_stored_19484 = glam_release!(_G_stored_19484, glam_args)
        _G_stored_19491 = glam_release!(_G_stored_19491, glam_args)
        _active_19374 = glam_release!(_active_19374, glam_args)
        if __active_19374_in_alt_19475[]
            __active_19374_in_alt_19475 = glam_release!(__active_19374_in_alt_19475, glam_args)
        else
            __active_19374_in_alt_19475 = glam_release!(__active_19374_in_alt_19475, glam_args)
        end
        __D_new_new_19387_in_alt_19496 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
        (__D_new_new_19387_in_alt_19496, D, ) = kernel_ab4f6986d5ef4ab3aafb460db7d37784(__D_new_new_19387_in_dense_19479, D, __D_new_new_19387_in_alt_19496)
        __D_new_new_19387_in_dense_19479 = glam_release!(__D_new_new_19387_in_dense_19479, glam_args)
        if __D_new_new_19387_in_alt_19496[]
            __D_new_new_19387_in_alt_19496 = glam_release!(__D_new_new_19387_in_alt_19496, glam_args)
        else
            __D_new_new_19387_in_alt_19496 = glam_release!(__D_new_new_19387_in_alt_19496, glam_args)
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
