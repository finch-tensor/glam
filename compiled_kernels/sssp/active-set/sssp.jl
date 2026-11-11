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
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#11957 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#11957, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_f006b28c69d94a37a9a4527bd3417722_scalars(v0,v1,v2)
        v2[] := finch_size(v0,0)
        return v2,v0,v1
    end
end)

function kernel_f006b28c69d94a37a9a4527bd3417722(v0, v1, v2)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_results = kernel_f006b28c69d94a37a9a4527bd3417722_scalars(v0, glam_s_v1, glam_s_v2)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 1
# arguments: G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), #init_arg#11958 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #init_arg#11958, D, G, source
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{0, Int64}(0)
        v3 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_79a45dcad3d346b3979d07c192b035f2_scalars(v0,v1,v2,v3)
        v3[] := finch_size(v0,0)
        return v3,v1,v0,v2
    end
end)

function kernel_79a45dcad3d346b3979d07c192b035f2(v0, v1, v2, v3)
    glam_s_v2 = Finch.Scalar{0, Int64}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{0, Int64}(glam_scalar_value(v3))
    glam_results = kernel_79a45dcad3d346b3979d07c192b035f2_scalars(v0, v1, glam_s_v2, glam_s_v3)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 2
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), source :: FiberTensorFType(ElementLevelFType(fv=0)), D_new :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #init_arg#11964 :: FiberTensorFType(ElementLevelFType(fv=0)), ##active#11960_nnz_count#11968 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_prev#11959, #active#11960, #init_arg#11964, D, G, ##active#11960_nnz_count#11968
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Scalar{0, Int64}(0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Scalar{0, Int64}(0)
        v7 = Finch.Scalar{0, Int64}(0)
        v8 = 1
    Finch.@finch_kernel function kernel_46dfc59e26ef44939c9832690aa19baa_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v0 .= Inf
        v0[identity(v1[] + 1)] <<Finch.initwrite(Inf)>>= 0.0
        v4 .= Inf
        v7 .= 0
        v5 .= Inf
        for v14 = 1:v8
            let v15 = v0[v14]
                v4[v14] <<Finch.initwrite(Inf)>>= v15
                v7[] += !isequal(v15,Inf)
                v5[v14] <<Finch.initwrite(Inf)>>= v15
            end
        end
        v6[] := finch_size(v2,0)
        return v5,v4,v6,v0,v3,v7
    end
end)

function kernel_46dfc59e26ef44939c9832690aa19baa(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v1 = Finch.Scalar{0, Int64}(glam_scalar_value(v1))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0, Int64}(glam_scalar_value(v7))
    glam_results = kernel_46dfc59e26ef44939c9832690aa19baa_scalars(v0, glam_s_v1, v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 3
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11962 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11966 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: #D_new_new#11961, #D_prev#11959, #active#11960, #changed#11962, #init_arg#11966, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v5 = Finch.Scalar{false, Bool}(false)
        v6 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_d3665321fbef4c24b77d106e9a7bcbf0_scalars(v0,v1,v2,v3,v4,v5,v6)
        v5[] := true
        v6[] := finch_size(v0,0)
        return v1,v2,v0,v5,v6,v3,v4
    end
end)

function kernel_d3665321fbef4c24b77d106e9a7bcbf0(v0, v1, v2, v3, v4, v5, v6)
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0, Int64}(glam_scalar_value(v6))
    glam_results = kernel_d3665321fbef4c24b77d106e9a7bcbf0_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 4
# arguments: #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#11962 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False)), #init_arg#11977 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##active#11960_alt#11965, ##active#11960_in_dense#11967, #D_new_new#11961, #D_prev#11959, #active#11960, #changed#11962, #init_arg#11977, D, G
eval(let
        v0 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v1 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v7 = Finch.Scalar{false, Bool}(false)
        v8 = Finch.Scalar{0, Int64}(0)
    Finch.@finch_kernel function kernel_3d5e73207f524789b9a811d00f233ffb_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8)
        v7[] := true
        v8[] := finch_size(v0,0)
        return v1,v7,v0,v2,v3,v4,v8,v5,v6
    end
end)

function kernel_3d5e73207f524789b9a811d00f233ffb(v0, v1, v2, v3, v4, v5, v6, v7, v8)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v7 = Finch.Scalar{false, Bool}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0, Int64}(glam_scalar_value(v8))
    glam_results = kernel_3d5e73207f524789b9a811d00f233ffb_scalars(v0, v1, v2, v3, glam_s_v4, v5, v6, glam_s_v7, glam_s_v8)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    return map(x -> x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 5
# arguments: ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #changed#11962 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_in_dense#11967, #D_new_new#11961, #D_prev#11959, #active#11960, #changed#11962, D, G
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
    Finch.@finch_kernel function kernel_3a338ee2adca4add8222e8e115d391b9_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9)
        v9[] := true
        return v0,v9,v1,v2,v3,v4,v5,v6,v7,v8
    end
end)

function kernel_3a338ee2adca4add8222e8e115d391b9(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{false, Bool}(glam_scalar_value(v9))
    glam_results = kernel_3a338ee2adca4add8222e8e115d391b9_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, v7, v8, glam_s_v9)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 6
# arguments: ##active#11960_stored#11981 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_est#11983 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#11961_use_dense#11980 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11980, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_0417979703f4470aa9f7a8df99584776_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v11[] := (v10[] > (0.04 * finch_size(v3,0)))
        return v4,v11,v5,v3,v6,v2,v7,v8,v9,v1
    end
end)

function kernel_0417979703f4470aa9f7a8df99584776(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_0417979703f4470aa9f7a8df99584776_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 7
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_nnz_count#11979 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#11961_alt#11976, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G, ##D_new_new#11961_nnz_count#11979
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
    Finch.@finch_kernel function kernel_9559138c9fd64addb98aef30e673e5d0_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_9559138c9fd64addb98aef30e673e5d0(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_9559138c9fd64addb98aef30e673e5d0_scalars(v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x, glam_results)
end

# block kernel 8
# arguments: ##D_new_new#11961_stored#11984 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_use_dense#11980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_to_sparse#11985 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_to_sparse#11985, ##D_new_new#11961_use_dense#11980, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v5 = Finch.Scalar{0.0, Float64}(0.0)
        v6 = Finch.Scalar{0.0, Float64}(0.0)
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v10 = Finch.Scalar{false, Bool}(false)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_50c8b994ca934efdae25f8dfb7316ae7_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := (v0[] > (0.04 * finch_size(v1,0)))
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= !(v10[])
        return v2,v11,v10,v3,v1,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_50c8b994ca934efdae25f8dfb7316ae7(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_50c8b994ca934efdae25f8dfb7316ae7_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 9
# arguments: #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_use_dense#11980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11980, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_65ce8d4e539740ee9c37e1ec056675df_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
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

function kernel_65ce8d4e539740ee9c37e1ec056675df(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_results = kernel_65ce8d4e539740ee9c37e1ec056675df_scalars(v0, glam_s_v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, v9, v10)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    return map(x -> x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x, glam_results)
end

# block kernel 10
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_use_dense#11980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11980, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_5af273feecc4425eac478ed46d07db97_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_5af273feecc4425eac478ed46d07db97(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_5af273feecc4425eac478ed46d07db97_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 11
# arguments: ##D_new_new#11961_use_dense#11980 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_f3b4ad4eb052424f91429d6db9621e13_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        v10 .= false
        v10[] <<Finch.initwrite(false)>>= v0[]
        return v1,v10,v2,v3,v4,v5,v6,v7,v8,v9
    end
end)

function kernel_f3b4ad4eb052424f91429d6db9621e13(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v10 = Finch.Scalar{false, Bool}(glam_scalar_value(v10))
    glam_results = kernel_f3b4ad4eb052424f91429d6db9621e13_scalars(glam_s_v0, v1, v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, glam_s_v10)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 12
# arguments: ###active#11960_alt#11965_stored#11987 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_est#11989 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#11961_use_dense#11986 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11986, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v2 = Finch.Scalar{0.0, Float64}(0.0)
        v3 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Scalar{0.0, Float64}(0.0)
        v11 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_6f8a93a6f30d4871b261209ee9f388e6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v10[] := min((max(min(v0[],finch_size(v1,0)),1) * max(v2[],1)),finch_size(v3,0))
        v11[] := (v10[] > (0.04 * finch_size(v3,0)))
        return v4,v11,v5,v3,v6,v7,v2,v8,v9,v1
    end
end)

function kernel_6f8a93a6f30d4871b261209ee9f388e6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v2))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v10))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_6f8a93a6f30d4871b261209ee9f388e6_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, v6, glam_s_v7, v8, v9, glam_s_v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 13
# arguments: ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_nnz_count#11979 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#11961_alt#11976, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G, ##D_new_new#11961_nnz_count#11979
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
    Finch.@finch_kernel function kernel_6071185391b9424eb315b6171400f1ee_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_6071185391b9424eb315b6171400f1ee(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v4 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v9 = Finch.Scalar{0, Int64}(glam_scalar_value(v9))
    glam_results = kernel_6071185391b9424eb315b6171400f1ee_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, v7, v8, glam_s_v9, v10, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v9, glam_s_v9)
    return map(x -> x === glam_s_v9 ? v9 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 14
# arguments: ##D_new_new#11961_stored#11990 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_use_dense#11986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_to_sparse#11991 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_to_sparse#11991, ##D_new_new#11961_use_dense#11986, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_50c8b994ca934efdae25f8dfb7316ae7

# block kernel 15
# arguments: #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_use_dense#11986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11986, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_65ce8d4e539740ee9c37e1ec056675df

# block kernel 16
# arguments: ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_use_dense#11986 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_use_dense#11986, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_171ab9ff402f4f1fb7079338df3a0d27_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v12)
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

function kernel_171ab9ff402f4f1fb7079338df3a0d27(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v12)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v5 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_results = kernel_171ab9ff402f4f1fb7079338df3a0d27_scalars(v0, v1, glam_s_v2, v3, v4, glam_s_v5, glam_s_v6, v7, v8, v9, v10, v12)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    return map(x -> x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 17
# arguments: ##D_new_new#11961_use_dense#11986 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_f3b4ad4eb052424f91429d6db9621e13

# block kernel 18
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_3cac17c69ee34d5b939bf9d34eb5e493_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v2,v3,v4,v1,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_3cac17c69ee34d5b939bf9d34eb5e493(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_3cac17c69ee34d5b939bf9d34eb5e493_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 19
# arguments: #D_stored#11970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#11961_stored#11971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_est#11972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Scalar{0.0, Float64}(0.0)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v4 = Finch.Scalar{false, Bool}(false)
        v5 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Scalar{0.0, Float64}(0.0)
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v11 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v12 = Finch.Scalar{0.0, Float64}(0.0)
        v13 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_ec2954809707413cabffa8df3e14cf46_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12,v13)
        v12[] := min(min(v0[],v1[]),finch_size(v2,0))
        v13[] := (v12[] > (0.04 * finch_size(v2,0)))
        return v3,v4,v5,v13,v6,v7,v8,v9,v2,v10,v11
    end
end)

function kernel_ec2954809707413cabffa8df3e14cf46(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v1))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v12 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v12))
    glam_s_v13 = Finch.Scalar{false, Bool}(glam_scalar_value(v13))
    glam_results = kernel_ec2954809707413cabffa8df3e14cf46_scalars(glam_s_v0, glam_s_v1, v2, v3, glam_s_v4, v5, v6, v7, glam_s_v8, glam_s_v9, v10, v11, glam_s_v12, glam_s_v13)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v12, glam_s_v12)
    glam_scalar_store!(v13, glam_s_v13)
    return map(x -> x === glam_s_v13 ? v13 : x === glam_s_v12 ? v12 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v4 ? v4 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 20
# arguments: #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11960_nnz_count#11968 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G, ##active#11960_nnz_count#11968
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
    Finch.@finch_kernel function kernel_1e6f617bbd38401ca23412a9e54a2274_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_1e6f617bbd38401ca23412a9e54a2274(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_1e6f617bbd38401ca23412a9e54a2274_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 21
# arguments: ##active#11960_stored#11973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_to_sparse#11974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_to_sparse#11974, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
eval(let
        v0 = Finch.Scalar{0.0, Float64}(0.0)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v3 = Finch.Scalar{false, Bool}(false)
        v4 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Bool[], Finch.PlusOneVector(Int64[])))
        v5 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v6 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v7 = Finch.Scalar{0.0, Float64}(0.0)
        v8 = Finch.Scalar{0.0, Float64}(0.0)
        v9 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v10 = Finch.Tensor(Finch.DenseLevel(Finch.SparseListLevel(Finch.ElementLevel(Inf, Float64[]), 1, Finch.PlusOneVector(Int64[]), Finch.PlusOneVector(Int64[])), 1))
        v11 = Finch.Scalar{false, Bool}(false)
        v12 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_5330e131ad244dd2b861113aa37770ed_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
        v11[] := (v0[] > (0.04 * finch_size(v1,0)))
        v12 .= false
        v12[] <<Finch.initwrite(false)>>= !(v11[])
        return v2,v3,v4,v12,v11,v5,v6,v7,v8,v1,v9,v10
    end
end)

function kernel_5330e131ad244dd2b861113aa37770ed(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v0 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v0))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_s_v12 = Finch.Scalar{false, Bool}(glam_scalar_value(v12))
    glam_results = kernel_5330e131ad244dd2b861113aa37770ed_scalars(glam_s_v0, v1, v2, glam_s_v3, v4, v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, glam_s_v12)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    glam_scalar_store!(v12, glam_s_v12)
    return map(x -> x === glam_s_v12 ? v12 : x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v3 ? v3 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 22
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_542695b1240c4f38b5b7b93e2ec342b6_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_542695b1240c4f38b5b7b93e2ec342b6(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_542695b1240c4f38b5b7b93e2ec342b6_scalars(v0, v1, glam_s_v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 23
# arguments: #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_105df5bfe0ea49d9aa3ba05879637c67_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_105df5bfe0ea49d9aa3ba05879637c67(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_105df5bfe0ea49d9aa3ba05879637c67_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 24
# arguments: D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf))))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_2932497ff4eb48d0ba0bd2521fa815e5_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10)
        for v18 = 1:v10
            v0[v18] <<min>>= v1[v18]
        end
        return v1,v2,v3,v4,v5,v6,v7,v8,v0,v9
    end
end)

function kernel_2932497ff4eb48d0ba0bd2521fa815e5(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10)
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_2932497ff4eb48d0ba0bd2521fa815e5_scalars(v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x, glam_results)
end

# block kernel 25
# arguments: #D_stored#11970 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##D_new_new#11961_stored#11971 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_est#11972 :: FiberTensorFType(ElementLevelFType(fv=0.0)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_ec2954809707413cabffa8df3e14cf46

# block kernel 26
# arguments: ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11960_nnz_count#11968 :: FiberTensorFType(ElementLevelFType(fv=0))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G, ##active#11960_nnz_count#11968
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
    Finch.@finch_kernel function kernel_64acc6da4ba34569b4c421171b438109_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_64acc6da4ba34569b4c421171b438109(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v10 = Finch.Scalar{0, Int64}(glam_scalar_value(v10))
    glam_results = kernel_64acc6da4ba34569b4c421171b438109_scalars(v0, v1, v2, glam_s_v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, glam_s_v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v10, glam_s_v10)
    return map(x -> x === glam_s_v10 ? v10 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 27
# arguments: ##active#11960_stored#11973 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_to_sparse#11974 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_to_sparse#11974, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_5330e131ad244dd2b861113aa37770ed

# block kernel 28
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
# reuses kernel_542695b1240c4f38b5b7b93e2ec342b6

# block kernel 29
# arguments: ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf)))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_fd1999bef9444c7e85324d687ebab0b3_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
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

function kernel_fd1999bef9444c7e85324d687ebab0b3(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_results = kernel_fd1999bef9444c7e85324d687ebab0b3_scalars(v0, v1, v2, glam_s_v3, glam_s_v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, v11)
    glam_scalar_store!(v3, glam_s_v3)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    return map(x -> x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x === glam_s_v3 ? v3 : x, glam_results)
end

# block kernel 30
# arguments: ##active#11960_use_dense#11969 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_in_dense#11967, ##active#11960_use_dense#11969, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, D, G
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
    Finch.@finch_kernel function kernel_7f03e39d03484dcf9f502d9e1f35f594_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11)
        v11 .= false
        v11[] <<Finch.initwrite(false)>>= v0[]
        return v1,v2,v3,v11,v0,v4,v5,v6,v7,v8,v9,v10
    end
end)

function kernel_7f03e39d03484dcf9f502d9e1f35f594(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_s_v6 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v6))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7f03e39d03484dcf9f502d9e1f35f594_scalars(glam_s_v0, v1, glam_s_v2, v3, v4, v5, glam_s_v6, glam_s_v7, v8, v9, v10, glam_s_v11)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v7 ? v7 : x === glam_s_v6 ? v6 : x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 31
# arguments: #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_in_dense#11967, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, #changed#11962, D, G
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
    Finch.@finch_kernel function kernel_0db6247dc3b34f829a22a4312f409590_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_0db6247dc3b34f829a22a4312f409590(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v6 = Finch.Scalar{false, Bool}(glam_scalar_value(v6))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v9 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v9))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_0db6247dc3b34f829a22a4312f409590_scalars(v0, v1, v2, v3, glam_s_v4, v5, glam_s_v6, v7, glam_s_v8, glam_s_v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v6, glam_s_v6)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v9, glam_s_v9)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v9 ? v9 : x === glam_s_v8 ? v8 : x === glam_s_v6 ? v6 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 32
# arguments: ##active#11960_alt#11965 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #D_prev#11959 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_alt#11976 :: FiberTensorFType(SparseByteMapLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False)), #D_new_new#11961 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), #G_stored#11982 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #G_stored#11988 :: FiberTensorFType(ElementLevelFType(fv=0.0)), #active#11960 :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), G :: FiberTensorFType(DenseLevelFType(SparseListLevelFType(ElementLevelFType(fv=inf)))), #changed#11962 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_alt#11976, ##D_new_new#11961_in_dense#11978, ##active#11960_alt#11965, ##active#11960_in_dense#11967, #D_new_new#11961, #D_prev#11959, #G_stored#11982, #G_stored#11988, #active#11960, #changed#11962, D, G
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
    Finch.@finch_kernel function kernel_7d79172e6b8644a3a9f5195abc9dc857_scalars(v0,v1,v2,v3,v4,v5,v6,v7,v8,v9,v10,v11,v12)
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

function kernel_7d79172e6b8644a3a9f5195abc9dc857(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12)
    glam_s_v4 = Finch.Scalar{false, Bool}(glam_scalar_value(v4))
    glam_s_v5 = Finch.Scalar{false, Bool}(glam_scalar_value(v5))
    glam_s_v7 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v7))
    glam_s_v8 = Finch.Scalar{0.0, Float64}(glam_scalar_value(v8))
    glam_s_v11 = Finch.Scalar{false, Bool}(glam_scalar_value(v11))
    glam_results = kernel_7d79172e6b8644a3a9f5195abc9dc857_scalars(v0, v1, v2, v3, glam_s_v4, glam_s_v5, v6, glam_s_v7, glam_s_v8, v9, v10, glam_s_v11, v12)
    glam_scalar_store!(v4, glam_s_v4)
    glam_scalar_store!(v5, glam_s_v5)
    glam_scalar_store!(v7, glam_s_v7)
    glam_scalar_store!(v8, glam_s_v8)
    glam_scalar_store!(v11, glam_s_v11)
    return map(x -> x === glam_s_v11 ? v11 : x === glam_s_v8 ? v8 : x === glam_s_v7 ? v7 : x === glam_s_v5 ? v5 : x === glam_s_v4 ? v4 : x, glam_results)
end

# block kernel 33
# arguments: ##active#11960_in_dense#11967 :: FiberTensorFType(ElementLevelFType(fv=False)), ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##active#11960_in_alt#11975 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_in_dense#11978, ##active#11960_in_alt#11975, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Scalar{false, Bool}(false)
        v2 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v3 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_4ccd38756c524564b22f501447ffc16d_scalars(v0,v1,v2,v3)
        v3 .= false
        v3[] <<Finch.initwrite(false)>>= !(v0[])
        return v1,v3,v2
    end
end)

function kernel_4ccd38756c524564b22f501447ffc16d(v0, v1, v2, v3)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v1 = Finch.Scalar{false, Bool}(glam_scalar_value(v1))
    glam_s_v3 = Finch.Scalar{false, Bool}(glam_scalar_value(v3))
    glam_results = kernel_4ccd38756c524564b22f501447ffc16d_scalars(glam_s_v0, glam_s_v1, v2, glam_s_v3)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v1, glam_s_v1)
    glam_scalar_store!(v3, glam_s_v3)
    return map(x -> x === glam_s_v3 ? v3 : x === glam_s_v1 ? v1 : x === glam_s_v0 ? v0 : x, glam_results)
end

# block kernel 34
# arguments: ##D_new_new#11961_in_dense#11978 :: FiberTensorFType(ElementLevelFType(fv=False)), D :: FiberTensorFType(DenseLevelFType(ElementLevelFType(fv=inf))), ##D_new_new#11961_in_alt#11992 :: FiberTensorFType(ElementLevelFType(fv=False))
# produces: ##D_new_new#11961_in_alt#11992, D
eval(let
        v0 = Finch.Scalar{false, Bool}(false)
        v1 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Float64[]), 1))
        v2 = Finch.Scalar{false, Bool}(false)
    Finch.@finch_kernel function kernel_a4254dfeb65842b0a61345cb679be8c5_scalars(v0,v1,v2)
        v2 .= false
        v2[] <<Finch.initwrite(false)>>= !(v0[])
        return v2,v1
    end
end)

function kernel_a4254dfeb65842b0a61345cb679be8c5(v0, v1, v2)
    glam_s_v0 = Finch.Scalar{false, Bool}(glam_scalar_value(v0))
    glam_s_v2 = Finch.Scalar{false, Bool}(glam_scalar_value(v2))
    glam_results = kernel_a4254dfeb65842b0a61345cb679be8c5_scalars(glam_s_v0, v1, glam_s_v2)
    glam_scalar_store!(v0, glam_s_v0)
    glam_scalar_store!(v2, glam_s_v2)
    return map(x -> x === glam_s_v2 ? v2 : x === glam_s_v0 ? v0 : x, glam_results)
end

glam_alloc_1() = Finch.Tensor(Finch.ElementLevel(0, Vector{Int64}(undef, 1)))
const GLAM_POOL_1 = glam_pool(typeof(glam_alloc_1()))
glam_alloc_2(d1) = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, Vector{Float64}(undef, d1)), d1))
const GLAM_POOL_2 = glam_pool(typeof(glam_alloc_2(1)))
glam_alloc_3() = Finch.Tensor(Finch.ElementLevel(false, Vector{Bool}(undef, 1)))
const GLAM_POOL_3 = glam_pool(typeof(glam_alloc_3()))
glam_alloc_4() = Finch.Tensor(Finch.ElementLevel(0.0, Vector{Float64}(undef, 1)))
const GLAM_POOL_4 = glam_pool(typeof(glam_alloc_4()))
glam_alloc_5(d1) = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), d1)), d1, Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, d1), Finch.PlusOneVector(Int64[])))
const GLAM_POOL_5 = glam_pool(typeof(glam_alloc_5(1)))

function sssp(G, source)
    local _init_arg_11957, D, _init_arg_11958, D_new, _active_11960, _D_prev_11959, _init_arg_11964, __active_11960_nnz_count_11968, _D_new_new_11961, __D_new_new_11961_nnz_count_11979, _changed_11962, _init_arg_11966, __active_11960_alt_11965, __active_11960_in_dense_11967, _init_arg_11977, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, _G_stored_11982, _G_stored_11988, __active_11960_stored_11981, __D_new_new_11961_est_11983, __D_new_new_11961_use_dense_11980, __D_new_new_11961_stored_11984, __D_new_new_11961_to_sparse_11985, ___active_11960_alt_11965_stored_11987, __D_new_new_11961_est_11989, __D_new_new_11961_use_dense_11986, __D_new_new_11961_stored_11990, __D_new_new_11961_to_sparse_11991, _D_stored_11970, __D_new_new_11961_stored_11971, __active_11960_est_11972, __active_11960_use_dense_11969, __active_11960_stored_11973, __active_11960_to_sparse_11974, __active_11960_in_alt_11975, __D_new_new_11961_in_alt_11992
    glam_args = (G, source, )
    _init_arg_11957 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_11957, G, source, ) = kernel_f006b28c69d94a37a9a4527bd3417722(G, source, _init_arg_11957)
    D = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11957[]))), Int(_init_arg_11957[])))
    _init_arg_11957 = glam_release!(_init_arg_11957, glam_args)
    _init_arg_11958 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_init_arg_11958, D, G, source, ) = kernel_79a45dcad3d346b3979d07c192b035f2(G, D, source, _init_arg_11958)
    D_new = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11958[]))), Int(_init_arg_11958[])))
    _init_arg_11958 = glam_release!(_init_arg_11958, glam_args)
    _active_11960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
    _D_prev_11959 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(D, 0), ))
    _init_arg_11964 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    __active_11960_nnz_count_11968 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_prev_11959, _active_11960, _init_arg_11964, D, G, __active_11960_nnz_count_11968, ) = kernel_46dfc59e26ef44939c9832690aa19baa(D, source, D_new, G, _active_11960, _D_prev_11959, _init_arg_11964, __active_11960_nnz_count_11968, finch_size(D, 0))
    D_new = glam_release!(D_new, glam_args)
    _D_new_new_11961 = Finch.Tensor(Finch.DenseLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11964[]))), Int(_init_arg_11964[])))
    _init_arg_11964 = glam_release!(_init_arg_11964, glam_args)
    __D_new_new_11961_nnz_count_11979 = Finch.Tensor(Finch.ElementLevel(0, fill(Int64(0), 1)))
    _changed_11962 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_11966 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (_D_new_new_11961, _D_prev_11959, _active_11960, _changed_11962, _init_arg_11966, D, G, ) = kernel_d3665321fbef4c24b77d106e9a7bcbf0(_active_11960, _D_new_new_11961, _D_prev_11959, D, G, _changed_11962, _init_arg_11966)
    __active_11960_alt_11965 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11966[]))), Int(_init_arg_11966[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11966[])), Finch.PlusOneVector(Int64[])))
    _init_arg_11966 = glam_release!(_init_arg_11966, glam_args)
    __active_11960_in_dense_11967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    _init_arg_11977 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
    (__active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _D_prev_11959, _active_11960, _changed_11962, _init_arg_11977, D, G, ) = kernel_3d5e73207f524789b9a811d00f233ffb(_D_new_new_11961, __active_11960_alt_11965, _D_prev_11959, _active_11960, _changed_11962, D, G, __active_11960_in_dense_11967, _init_arg_11977)
    __D_new_new_11961_alt_11976 = Finch.Tensor(Finch.SparseByteMapLevel(Finch.ElementLevel(Inf, fill(Float64(Inf), Int(_init_arg_11977[]))), Int(_init_arg_11977[]), Finch.PlusOneVector(zeros(Int64, 2)), zeros(Bool, Int(_init_arg_11977[])), Finch.PlusOneVector(Int64[])))
    _init_arg_11977 = glam_release!(_init_arg_11977, glam_args)
    __D_new_new_11961_in_dense_11978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _D_prev_11959, _active_11960, _changed_11962, D, G, ) = kernel_3a338ee2adca4add8222e8e115d391b9(__D_new_new_11961_alt_11976, __active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _D_prev_11959, _active_11960, _changed_11962, D, G, __D_new_new_11961_in_dense_11978)
    _G_stored_11982 = glam_dimension_size(G, 1)
    _G_stored_11988 = glam_dimension_size(G, 1)
    while _changed_11962[]
        _changed_11962 = glam_release!(_changed_11962, glam_args)
        __D_new_new_11961_in_dense_11978 = glam_release!(__D_new_new_11961_in_dense_11978, glam_args)
        if __active_11960_in_dense_11967[]
            __active_11960_in_dense_11967 = glam_release!(__active_11960_in_dense_11967, glam_args)
            __active_11960_stored_11981 = glam_nnz(_active_11960, __active_11960_nnz_count_11968, 0)
            __D_new_new_11961_est_11983 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_11961_use_dense_11980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_0417979703f4470aa9f7a8df99584776(__active_11960_stored_11981, G, _G_stored_11982, _D_new_new_11961, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_prev_11959, _G_stored_11988, _active_11960, D, __D_new_new_11961_est_11983, __D_new_new_11961_use_dense_11980)
            __D_new_new_11961_est_11983 = glam_release!(__D_new_new_11961_est_11983, glam_args)
            __active_11960_stored_11981 = glam_release!(__active_11960_stored_11981, glam_args)
            if __D_new_new_11961_use_dense_11980[]
                __D_new_new_11961_nnz_count_11979 = glam_release!(__D_new_new_11961_nnz_count_11979, glam_args)
                _D_new_new_11961 = glam_release!(_D_new_new_11961, glam_args)
                _D_new_new_11961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                __D_new_new_11961_nnz_count_11979 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_nnz_count_11979, ) = kernel_9559138c9fd64addb98aef30e673e5d0(_active_11960, G, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, _D_new_new_11961, __D_new_new_11961_nnz_count_11979, finch_size(_active_11960, 0), finch_size(G, 1))
                __D_new_new_11961_use_dense_11980 = glam_release!(__D_new_new_11961_use_dense_11980, glam_args)
                __D_new_new_11961_stored_11984 = glam_nnz(_D_new_new_11961, __D_new_new_11961_nnz_count_11979, 0)
                __D_new_new_11961_use_dense_11980 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_11961_to_sparse_11985 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_to_sparse_11985, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_50c8b994ca934efdae25f8dfb7316ae7(__D_new_new_11961_stored_11984, _D_new_new_11961, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_use_dense_11980, __D_new_new_11961_to_sparse_11985)
                __D_new_new_11961_stored_11984 = glam_release!(__D_new_new_11961_stored_11984, glam_args)
                if __D_new_new_11961_to_sparse_11985[]
                    __D_new_new_11961_to_sparse_11985 = glam_release!(__D_new_new_11961_to_sparse_11985, glam_args)
                    __D_new_new_11961_alt_11976 = glam_release!(__D_new_new_11961_alt_11976, glam_args)
                    __D_new_new_11961_alt_11976 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_11961, 0), ))
                    (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_65ce8d4e539740ee9c37e1ec056675df(_D_new_new_11961, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_alt_11976, finch_size(_D_new_new_11961, 0))
                else
                    __D_new_new_11961_to_sparse_11985 = glam_release!(__D_new_new_11961_to_sparse_11985, glam_args)
                end
            else
                __D_new_new_11961_alt_11976 = glam_release!(__D_new_new_11961_alt_11976, glam_args)
                __D_new_new_11961_alt_11976 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_5af273feecc4425eac478ed46d07db97(_active_11960, G, __D_new_new_11961_use_dense_11980, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, __D_new_new_11961_alt_11976, finch_size(_active_11960, 0), finch_size(G, 1))
            end
            __D_new_new_11961_in_dense_11978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_f3b4ad4eb052424f91429d6db9621e13(__D_new_new_11961_use_dense_11980, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_in_dense_11978)
            __D_new_new_11961_use_dense_11980 = glam_release!(__D_new_new_11961_use_dense_11980, glam_args)
        else
            __active_11960_in_dense_11967 = glam_release!(__active_11960_in_dense_11967, glam_args)
            ___active_11960_alt_11965_stored_11987 = glam_dimension_size(__active_11960_alt_11965, 0)
            __D_new_new_11961_est_11989 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __D_new_new_11961_use_dense_11986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11986, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_6f8a93a6f30d4871b261209ee9f388e6(___active_11960_alt_11965_stored_11987, G, _G_stored_11988, _D_new_new_11961, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _active_11960, D, __D_new_new_11961_est_11989, __D_new_new_11961_use_dense_11986)
            ___active_11960_alt_11965_stored_11987 = glam_release!(___active_11960_alt_11965_stored_11987, glam_args)
            __D_new_new_11961_est_11989 = glam_release!(__D_new_new_11961_est_11989, glam_args)
            if __D_new_new_11961_use_dense_11986[]
                __D_new_new_11961_nnz_count_11979 = glam_release!(__D_new_new_11961_nnz_count_11979, glam_args)
                _D_new_new_11961 = glam_release!(_D_new_new_11961, glam_args)
                _D_new_new_11961 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(G, 1), ))
                __D_new_new_11961_nnz_count_11979 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_nnz_count_11979, ) = kernel_6071185391b9424eb315b6171400f1ee(__active_11960_alt_11965, G, __D_new_new_11961_alt_11976, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, _D_new_new_11961, __D_new_new_11961_nnz_count_11979, finch_size(__active_11960_alt_11965, 0), finch_size(G, 1))
                __D_new_new_11961_use_dense_11986 = glam_release!(__D_new_new_11961_use_dense_11986, glam_args)
                __D_new_new_11961_stored_11990 = glam_nnz(_D_new_new_11961, __D_new_new_11961_nnz_count_11979, 0)
                __D_new_new_11961_use_dense_11986 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __D_new_new_11961_to_sparse_11991 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_to_sparse_11991, __D_new_new_11961_use_dense_11986, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_50c8b994ca934efdae25f8dfb7316ae7(__D_new_new_11961_stored_11990, _D_new_new_11961, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_use_dense_11986, __D_new_new_11961_to_sparse_11991)
                __D_new_new_11961_stored_11990 = glam_release!(__D_new_new_11961_stored_11990, glam_args)
                if __D_new_new_11961_to_sparse_11991[]
                    __D_new_new_11961_to_sparse_11991 = glam_release!(__D_new_new_11961_to_sparse_11991, glam_args)
                    __D_new_new_11961_alt_11976 = glam_release!(__D_new_new_11961_alt_11976, glam_args)
                    __D_new_new_11961_alt_11976 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_11961, 0), ))
                    (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11986, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_65ce8d4e539740ee9c37e1ec056675df(_D_new_new_11961, __D_new_new_11961_use_dense_11986, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_alt_11976, finch_size(_D_new_new_11961, 0))
                else
                    __D_new_new_11961_to_sparse_11991 = glam_release!(__D_new_new_11961_to_sparse_11991, glam_args)
                end
            else
                __D_new_new_11961_alt_11976 = glam_release!(__D_new_new_11961_alt_11976, glam_args)
                __D_new_new_11961_alt_11976 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(G, 1), ))
                (__D_new_new_11961_alt_11976, __D_new_new_11961_use_dense_11986, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_171ab9ff402f4f1fb7079338df3a0d27(__active_11960_alt_11965, G, __D_new_new_11961_use_dense_11986, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, __D_new_new_11961_alt_11976, finch_size(__active_11960_alt_11965, 0), finch_size(G, 1))
            end
            __D_new_new_11961_in_dense_11978 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_f3b4ad4eb052424f91429d6db9621e13(__D_new_new_11961_use_dense_11986, __D_new_new_11961_alt_11976, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __D_new_new_11961_in_dense_11978)
            __D_new_new_11961_use_dense_11986 = glam_release!(__D_new_new_11961_use_dense_11986, glam_args)
        end
        if __D_new_new_11961_in_dense_11978[]
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_3cac17c69ee34d5b939bf9d34eb5e493(D, _D_new_new_11961, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, G, finch_size(D, 0))
            _D_stored_11970 = glam_dimension_size(D, 0)
            __D_new_new_11961_stored_11971 = glam_nnz(_D_new_new_11961, __D_new_new_11961_nnz_count_11979, 0)
            __active_11960_est_11972 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_11960_use_dense_11969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_ec2954809707413cabffa8df3e14cf46(_D_stored_11970, __D_new_new_11961_stored_11971, _active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_est_11972, __active_11960_use_dense_11969)
            __D_new_new_11961_stored_11971 = glam_release!(__D_new_new_11961_stored_11971, glam_args)
            __active_11960_est_11972 = glam_release!(__active_11960_est_11972, glam_args)
            _D_stored_11970 = glam_release!(_D_stored_11970, glam_args)
            if __active_11960_use_dense_11969[]
                __active_11960_nnz_count_11968 = glam_release!(__active_11960_nnz_count_11968, glam_args)
                _active_11960 = glam_release!(_active_11960, glam_args)
                _active_11960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(_D_new_new_11961, 0), ))
                __active_11960_nnz_count_11968 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __active_11960_nnz_count_11968, ) = kernel_1e6f617bbd38401ca23412a9e54a2274(_D_new_new_11961, _D_prev_11959, D, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _G_stored_11982, _G_stored_11988, G, _active_11960, __active_11960_nnz_count_11968, finch_size(_D_new_new_11961, 0))
                __active_11960_use_dense_11969 = glam_release!(__active_11960_use_dense_11969, glam_args)
                __active_11960_stored_11973 = glam_nnz(_active_11960, __active_11960_nnz_count_11968, 0)
                __active_11960_use_dense_11969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_11960_to_sparse_11974 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_to_sparse_11974, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_5330e131ad244dd2b861113aa37770ed(__active_11960_stored_11973, _active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_use_dense_11969, __active_11960_to_sparse_11974)
                __active_11960_stored_11973 = glam_release!(__active_11960_stored_11973, glam_args)
                if __active_11960_to_sparse_11974[]
                    __active_11960_to_sparse_11974 = glam_release!(__active_11960_to_sparse_11974, glam_args)
                    __active_11960_alt_11965 = glam_release!(__active_11960_alt_11965, glam_args)
                    __active_11960_alt_11965 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_11960, 0), ))
                    (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_542695b1240c4f38b5b7b93e2ec342b6(_active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_alt_11965, finch_size(_active_11960, 0))
                else
                    __active_11960_to_sparse_11974 = glam_release!(__active_11960_to_sparse_11974, glam_args)
                end
            else
                __active_11960_alt_11965 = glam_release!(__active_11960_alt_11965, glam_args)
                __active_11960_alt_11965 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_D_new_new_11961, 0), ))
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_105df5bfe0ea49d9aa3ba05879637c67(_D_new_new_11961, _D_prev_11959, D, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_use_dense_11969, _G_stored_11982, _G_stored_11988, _active_11960, G, __active_11960_alt_11965, finch_size(_D_new_new_11961, 0))
            end
        else
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_2932497ff4eb48d0ba0bd2521fa815e5(D, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, G, finch_size(D, 0))
            _D_stored_11970 = glam_dimension_size(D, 0)
            __D_new_new_11961_stored_11971 = glam_dimension_size(__D_new_new_11961_alt_11976, 0)
            __active_11960_est_11972 = glam_acquire(glam_alloc_4, GLAM_POOL_4, ())
            __active_11960_use_dense_11969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_ec2954809707413cabffa8df3e14cf46(_D_stored_11970, __D_new_new_11961_stored_11971, _active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_est_11972, __active_11960_use_dense_11969)
            __D_new_new_11961_stored_11971 = glam_release!(__D_new_new_11961_stored_11971, glam_args)
            __active_11960_est_11972 = glam_release!(__active_11960_est_11972, glam_args)
            _D_stored_11970 = glam_release!(_D_stored_11970, glam_args)
            if __active_11960_use_dense_11969[]
                __active_11960_nnz_count_11968 = glam_release!(__active_11960_nnz_count_11968, glam_args)
                _active_11960 = glam_release!(_active_11960, glam_args)
                _active_11960 = glam_acquire(glam_alloc_2, GLAM_POOL_2, (finch_size(__D_new_new_11961_alt_11976, 0), ))
                __active_11960_nnz_count_11968 = glam_acquire(glam_alloc_1, GLAM_POOL_1, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __active_11960_nnz_count_11968, ) = kernel_64acc6da4ba34569b4c421171b438109(__D_new_new_11961_alt_11976, _D_prev_11959, D, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _G_stored_11982, _G_stored_11988, G, _active_11960, __active_11960_nnz_count_11968, finch_size(__D_new_new_11961_alt_11976, 0))
                __active_11960_use_dense_11969 = glam_release!(__active_11960_use_dense_11969, glam_args)
                __active_11960_stored_11973 = glam_nnz(_active_11960, __active_11960_nnz_count_11968, 0)
                __active_11960_use_dense_11969 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                __active_11960_to_sparse_11974 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_to_sparse_11974, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_5330e131ad244dd2b861113aa37770ed(__active_11960_stored_11973, _active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_use_dense_11969, __active_11960_to_sparse_11974)
                __active_11960_stored_11973 = glam_release!(__active_11960_stored_11973, glam_args)
                if __active_11960_to_sparse_11974[]
                    __active_11960_to_sparse_11974 = glam_release!(__active_11960_to_sparse_11974, glam_args)
                    __active_11960_alt_11965 = glam_release!(__active_11960_alt_11965, glam_args)
                    __active_11960_alt_11965 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(_active_11960, 0), ))
                    (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_542695b1240c4f38b5b7b93e2ec342b6(_active_11960, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, D, G, __active_11960_alt_11965, finch_size(_active_11960, 0))
                else
                    __active_11960_to_sparse_11974 = glam_release!(__active_11960_to_sparse_11974, glam_args)
                end
            else
                __active_11960_alt_11965 = glam_release!(__active_11960_alt_11965, glam_args)
                __active_11960_alt_11965 = glam_acquire(glam_alloc_5, GLAM_POOL_5, (finch_size(__D_new_new_11961_alt_11976, 0), ))
                (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_fd1999bef9444c7e85324d687ebab0b3(__D_new_new_11961_alt_11976, _D_prev_11959, D, __D_new_new_11961_in_dense_11978, __active_11960_use_dense_11969, _D_new_new_11961, _G_stored_11982, _G_stored_11988, _active_11960, G, __active_11960_alt_11965, finch_size(__D_new_new_11961_alt_11976, 0))
            end
        end
        __active_11960_in_dense_11967 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
        (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_in_dense_11967, __active_11960_use_dense_11969, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, ) = kernel_7f03e39d03484dcf9f502d9e1f35f594(__active_11960_use_dense_11969, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, D, G, __active_11960_in_dense_11967)
        if __active_11960_use_dense_11969[]
            __active_11960_use_dense_11969 = glam_release!(__active_11960_use_dense_11969, glam_args)
            _changed_11962 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, _changed_11962, D, G, ) = kernel_0db6247dc3b34f829a22a4312f409590(_active_11960, D, _D_prev_11959, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _G_stored_11982, _G_stored_11988, G, _changed_11962, finch_size(_active_11960, 0))
        else
            __active_11960_use_dense_11969 = glam_release!(__active_11960_use_dense_11969, glam_args)
            _changed_11962 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
            (__D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_alt_11965, __active_11960_in_dense_11967, _D_new_new_11961, _D_prev_11959, _G_stored_11982, _G_stored_11988, _active_11960, _changed_11962, D, G, ) = kernel_7d79172e6b8644a3a9f5195abc9dc857(__active_11960_alt_11965, D, _D_prev_11959, __D_new_new_11961_alt_11976, __D_new_new_11961_in_dense_11978, __active_11960_in_dense_11967, _D_new_new_11961, _G_stored_11982, _G_stored_11988, _active_11960, G, _changed_11962, finch_size(__active_11960_alt_11965, 0))
        end
    end
    _changed_11962 = glam_release!(_changed_11962, glam_args)
    __active_11960_in_alt_11975 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_11961_in_dense_11978, __active_11960_in_alt_11975, D, ) = kernel_4ccd38756c524564b22f501447ffc16d(__active_11960_in_dense_11967, __D_new_new_11961_in_dense_11978, D, __active_11960_in_alt_11975)
    __D_new_new_11961_alt_11976 = glam_release!(__D_new_new_11961_alt_11976, glam_args)
    __D_new_new_11961_nnz_count_11979 = glam_release!(__D_new_new_11961_nnz_count_11979, glam_args)
    __active_11960_alt_11965 = glam_release!(__active_11960_alt_11965, glam_args)
    __active_11960_in_dense_11967 = glam_release!(__active_11960_in_dense_11967, glam_args)
    __active_11960_nnz_count_11968 = glam_release!(__active_11960_nnz_count_11968, glam_args)
    _D_new_new_11961 = glam_release!(_D_new_new_11961, glam_args)
    _D_prev_11959 = glam_release!(_D_prev_11959, glam_args)
    _G_stored_11982 = glam_release!(_G_stored_11982, glam_args)
    _G_stored_11988 = glam_release!(_G_stored_11988, glam_args)
    _active_11960 = glam_release!(_active_11960, glam_args)
    if __active_11960_in_alt_11975[]
        __active_11960_in_alt_11975 = glam_release!(__active_11960_in_alt_11975, glam_args)
    else
        __active_11960_in_alt_11975 = glam_release!(__active_11960_in_alt_11975, glam_args)
    end
    __D_new_new_11961_in_alt_11992 = glam_acquire(glam_alloc_3, GLAM_POOL_3, ())
    (__D_new_new_11961_in_alt_11992, D, ) = kernel_a4254dfeb65842b0a61345cb679be8c5(__D_new_new_11961_in_dense_11978, D, __D_new_new_11961_in_alt_11992)
    __D_new_new_11961_in_dense_11978 = glam_release!(__D_new_new_11961_in_dense_11978, glam_args)
    if __D_new_new_11961_in_alt_11992[]
        __D_new_new_11961_in_alt_11992 = glam_release!(__D_new_new_11961_in_alt_11992, glam_args)
    else
        __D_new_new_11961_in_alt_11992 = glam_release!(__D_new_new_11961_in_alt_11992, glam_args)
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
